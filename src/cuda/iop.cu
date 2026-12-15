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

inline uint64_t host_compact_bits_u64(uint64_t x, uint64_t mask) noexcept {
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    uint64_t m = mask;
    while (m != 0ULL) {
        const uint32_t b = host_ctz_u64(m);
        res |= ((x >> b) & 1ULL) << out_bit;
        ++out_bit;
        m &= (m - 1ULL);
    }
    return res;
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
    uint32_t* h_pole_out = nullptr;    // Pinned 4 B pole/oob flag readback

    // Main reusable HBM3e slab arena shared by CudaZeroCheckSession & CudaLogUpGkrTree
    uint8_t* d_arena = nullptr;
    size_t arena_cap = 0;
    bool arena_in_use = false;

    // Small persistent auxiliary device workspace (reused across ZeroCheck, LogUp-GKR & Jagged rounds)
    ExtField* d_eq_lo = nullptr;
    size_t cap_eq_lo = 0;
    ExtField* d_eq_hi = nullptr;
    size_t cap_eq_hi = 0;
    ExtField* d_bout = nullptr;
    size_t cap_bout = 0;
    ExtField* d_out4 = nullptr;
    ExtField* d_acc3 = nullptr;
    ExtField* d_acc4 = nullptr;
    ExtField* d_tau = nullptr;
    size_t cap_tau = 0;
    ExtField* d_fold_w = nullptr;  // 128-ExtField multi-round eq weights for streamed folding (3 KiB, <= 7 rounds)
    uint32_t* d_pole = nullptr;
    bool aux_in_use = false;

    // Active zero-copy HBM3e host->device cached ranges (from ScopedGpuTreeDataCache / ScopedGpuFpSpanCache)
    std::vector<CachedRange> cached_ranges;

    void ensure_init() {
        if (initialized) return;
        cuda_ensure_vram_envelope();
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "iop create stream");
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_stage[i], cudaEventDisableTiming), "iop create stage event");
        }
        check_cuda(cudaMallocHost(&h_scalar_out, 16ULL * sizeof(ExtField)), "iop mallocHost h_scalar_out");
        check_cuda(cudaMallocHost(&h_pole_out, sizeof(uint32_t)), "iop mallocHost h_pole_out");
        check_cuda(cudaMalloc(&d_out4, 4ULL * sizeof(ExtField)), "iop malloc d_out4");
        check_cuda(cudaMalloc(&d_acc3, 3ULL * sizeof(ExtField)), "iop malloc d_acc3");
        check_cuda(cudaMalloc(&d_acc4, 4ULL * sizeof(ExtField)), "iop malloc d_acc4");
        check_cuda(cudaMalloc(&d_pole, sizeof(uint32_t)), "iop malloc d_pole");
        cap_bout = 4ULL * kMaxReduceBlocks;
        check_cuda(cudaMalloc(&d_bout, cap_bout * sizeof(ExtField)), "iop malloc d_bout");
        cap_tau = 64ULL;
        check_cuda(cudaMalloc(&d_tau, cap_tau * sizeof(ExtField)), "iop malloc d_tau");
        check_cuda(cudaMalloc(&d_fold_w, 128ULL * sizeof(ExtField)), "iop malloc d_fold_w");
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
                parallel_host_memcpy_omp(h_stage[slot], src_b + off, take);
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

    // Build LSB-first eq(gammas) (length 2^r <= 128) on host and upload race-free into d_fold_w.
    void upload_eq_weights_host(std::span<const ExtField> gammas) {
        ARCHZKP_CHECK(!gammas.empty() && gammas.size() <= 7U);
        std::array<ExtField, 128> h_w{};
        h_w[0] = ExtField::one();
        size_t len = 1;
        const ExtField one = ExtField::one();
        for (const ExtField& g : gammas) {
            const ExtField om = one - g;
            for (size_t i = len; i > 0; --i) {
                const ExtField v = h_w[i - 1];
                h_w[i - 1] = v * om;
                h_w[len + (i - 1)] = v * g;
            }
            len <<= 1;
        }
        upload_host_to_dev(d_fold_w, h_w.data(), len * sizeof(ExtField), false);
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
// Supports m_lo, m_hi <= 18 (covers all Gruen split-eq tables up to ell = 37).
__global__ __launch_bounds__(256) void build_split_eq_pair_kernel(const ExtField* __restrict__ pt,
                                                                  uint32_t m_lo,
                                                                  uint32_t m_hi,
                                                                  ExtField* __restrict__ eq_lo,
                                                                  ExtField* __restrict__ eq_hi) {
    __shared__ uint64_t s_pt[18 * 3];
    __shared__ uint64_t s_a[512 * 3];
    __shared__ uint64_t s_b[512 * 3];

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

    for (unsigned i0 = tid; i0 < n0; i0 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((i0 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, i0, acc);
    }
    for (unsigned i1 = tid; i1 < n1; i1 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((i1 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, i1, acc);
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
    __shared__ uint64_t s_pt[18 * 3];
    __shared__ uint64_t s_a[512 * 3];
    __shared__ uint64_t s_b[512 * 3];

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

    for (unsigned i0 = tid; i0 < n0; i0 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((i0 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, i0, acc);
    }
    for (unsigned i1 = tid; i1 < n1; i1 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((i1 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, i1, acc);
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
    ARCHZKP_CHECK(m_lo <= 18U && m_hi <= 18U);
    const size_t max_n = size_t(1) << std::max(m_lo, m_hi);
    const unsigned blocks_x = static_cast<unsigned>(std::min<size_t>((max_n + 255ULL) / 256ULL, 512ULL));
    build_split_eq_pair_kernel<<<dim3(blocks_x, 2U), 256, 0, stream>>>(d_pt, m_lo, m_hi, d_eq_lo, d_eq_hi);
    check_cuda(cudaGetLastError(), "build_split_eq_pair_kernel");
}

void launch_build_eq_table_gpu(const ExtField* d_pt,
                               uint32_t m,
                               ExtField* d_out,
                               IopGpuContext& ctx) {
    if (m <= 18U) {
        const size_t n = size_t(1) << m;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + 255ULL) / 256ULL, 512ULL));
        build_eq_table_small_kernel<<<blocks, 256, 0, ctx.stream>>>(d_pt, m, d_out);
        check_cuda(cudaGetLastError(), "build_eq_table_small_kernel");
        return;
    }
    ARCHZKP_CHECK(m <= 36U);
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

__global__ __launch_bounds__(256) void zc_accum_block_sums_ext_k4_kernel(const ExtField* __restrict__ block_in,
                                                                         unsigned num_blocks,
                                                                         ExtField* __restrict__ accum_4) {
    __shared__ uint64_t s_red[4][8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    ExtField a3 = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += 256U) {
        a0 += block_in[4U * b + 0U];
        a1 += block_in[4U * b + 1U];
        a2 += block_in[4U * b + 2U];
        a3 += block_in[4U * b + 3U];
    }

    a0 = dev_warp_reduce_ext(a0);
    a1 = dev_warp_reduce_ext(a1);
    a2 = dev_warp_reduce_ext(a2);
    a3 = dev_warp_reduce_ext(a3);

    if (lane == 0U) {
        dev_store_smem_ext(s_red[0], warp, a0);
        dev_store_smem_ext(s_red[1], warp, a1);
        dev_store_smem_ext(s_red[2], warp, a2);
        dev_store_smem_ext(s_red[3], warp, a3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_red[0], lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_red[1], lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_red[2], lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_red[3], lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            accum_4[0] += b0;
            accum_4[1] += b1;
            accum_4[2] += b2;
            accum_4[3] += b3;
        }
    }
}

__global__ __launch_bounds__(256) void zc_fold_multi_fp_kernel(const Fp* __restrict__ in_fp,
                                                               size_t out_len,
                                                               uint32_t fold_bits,
                                                               const ExtField* __restrict__ d_w,
                                                               ExtField* __restrict__ out_ext) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const Fp v = in_fp[base + static_cast<size_t>(j)];
            if (v.v != 0ULL) {
                acc += dev_load_smem_ext(s_w, j) * v;
            }
        }
        out_ext[i] = acc;
    }
}

__global__ __launch_bounds__(256) void zc_fold_multi_ext_kernel(const ExtField* __restrict__ in_ext,
                                                                size_t out_len,
                                                                uint32_t fold_bits,
                                                                const ExtField* __restrict__ d_w,
                                                                ExtField* __restrict__ out_ext) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField v = in_ext[base + static_cast<size_t>(j)];
            if (!v.is_zero()) {
                acc += dev_load_smem_ext(s_w, j) * v;
            }
        }
        out_ext[i] = acc;
    }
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

// Multi-round LSB-first MLE fold (M = 2^fold_bits <= 64) using precomputed eq(gammas) weights in SMEM.
// Single live ExtField accumulator -> guaranteed 0 B stack frame and 0 B spills on sm_90a!
__global__ __launch_bounds__(256) void logup_gkr_fold_multi2_kernel(const ExtField* __restrict__ q0_in,
                                                                    const ExtField* __restrict__ q1_in,
                                                                    size_t out_len,
                                                                    uint32_t fold_bits,
                                                                    const ExtField* __restrict__ d_w,
                                                                    ExtField* __restrict__ q0_out,
                                                                    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q0_in[base + j];
            q0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q1_in[base + j];
            q1_out[i] = acc;
        }
    }
}

__global__ __launch_bounds__(256) void logup_gkr_fold_multi4_kernel(const ExtField* __restrict__ p0_in,
                                                                    const ExtField* __restrict__ q0_in,
                                                                    const ExtField* __restrict__ p1_in,
                                                                    const ExtField* __restrict__ q1_in,
                                                                    size_t out_len,
                                                                    uint32_t fold_bits,
                                                                    const ExtField* __restrict__ d_w,
                                                                    ExtField* __restrict__ p0_out,
                                                                    ExtField* __restrict__ q0_out,
                                                                    ExtField* __restrict__ p1_out,
                                                                    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * p0_in[base + j];
            p0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q0_in[base + j];
            q0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * p1_in[base + j];
            p1_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q1_in[base + j];
            q1_out[i] = acc;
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
// GPU LogUp-GKR Leaf Materialization + Fused Rebuilt/Bottom-Layer Kernels (V2)
// ============================================================================

struct GpuLogUpColDev {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    const ExtField* kron_lo_ptr = nullptr;
    const ExtField* kron_hi_ptr = nullptr;
    uint64_t kron_lo_mask = 0ULL;
    uint32_t kron_m_lo = 0U;
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    Fp pair_scale = Fp::zero();
    Fp pair_shift = Fp::zero();
    ExtField pair_ext_scale0 = ExtField::zero();
    ExtField pair_ext_scale1 = ExtField::zero();
    uint64_t half_mask = 0ULL;     // Always 1ULL << (ell - 1U) for MSB-pair selection!
    uint64_t valid_len = ~0ULL;    // Jagged resident slice length (< logical_sub_sz => implicit zero padding!)
    size_t strip_take = 0ULL;      // For is_strip_contig == 2U: half_stripes * take
    uint8_t is_fp = 1U;
    uint8_t is_strip_contig = 0U;  // 0=resident/cached, 1=full-streamed(num_stripes*take), 2=half-streamed(half_stripes*take)
    uint8_t has_msb_pair = 0U;     // 0=none, 1=Fp pair, 2=Ext pair
    uint8_t col_mode = 0U;         // 0=table, 1=Kronecker eq_lo*eq_hi, 2=physical_index
};

__device__ __forceinline__ ExtField dev_eval_logup_col(const GpuLogUpColDev& c,
                                                       uint64_t row_idx,
                                                       size_t strip_pos) {
    if (c.col_mode == 1U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        ExtField v = c.kron_lo_ptr[idx & c.kron_lo_mask] * c.kron_hi_ptr[idx >> c.kron_m_lo];
        if (c.has_msb_pair == 2U) {
            const bool hi = ((row_idx & c.half_mask) != 0ULL);
            v = v * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0);
        }
        return v + ExtField(c.shift);
    }
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        return ExtField(Fp::from_raw_unchecked(idx) * c.scale + c.shift);
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    if (c.is_fp != 0U) {
        const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
        const Fp sc = hi ? c.pair_scale : c.scale;
        const Fp sh = hi ? c.pair_shift : c.shift;
        const Fp raw = (idx < c.valid_len) ? c.fp_ptr[idx] : Fp::zero();
        return ExtField(raw * sc + sh);
    }
    const ExtField raw_e = (idx < c.valid_len) ? c.ext_ptr[idx] : ExtField::zero();
    if (c.has_msb_pair == 2U) {
        const bool hi = ((row_idx & c.half_mask) != 0ULL);
        return raw_e * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0) + ExtField(c.shift);
    }
    return raw_e * c.scale + ExtField(c.shift);
}

__device__ __forceinline__ Fp dev_eval_logup_col_fp(const GpuLogUpColDev& c,
                                                    uint64_t row_idx,
                                                    size_t strip_pos) {
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        return Fp::from_raw_unchecked(idx) * c.scale + c.shift;
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
    const Fp sc = hi ? c.pair_scale : c.scale;
    const Fp sh = hi ? c.pair_shift : c.shift;
    const Fp raw = (idx < c.valid_len) ? c.fp_ptr[idx] : Fp::zero();
    return raw * sc + sh;
}

struct UnitFpGammaPowers {
    ExtField g1;
    ExtField g2;
    ExtField g3;
    ExtField g4;
    ExtField two_g1;
    ExtField four_g3;
};

inline UnitFpGammaPowers make_unit_fp_gamma_powers(ExtField gamma) noexcept {
    const ExtField g2 = gamma * gamma;
    const ExtField g3 = g2 * gamma;
    const ExtField g4 = g2 * g2;
    const ExtField two_g1 = gamma + gamma;
    const ExtField two_g3 = g3 + g3;
    const ExtField four_g3 = two_g3 + two_g3;
    return UnitFpGammaPowers{gamma, g2, g3, g4, two_g1, four_g3};
}

// Exact 4-leaf unit-numerator Fp reduction via monic Fp polynomial f(X) = prod (X - v_i):
//   q = f(gamma), p = f'(gamma). ZERO ExtField*ExtField muls, ZERO local arrays!
__device__ __forceinline__ void dev_reduce_4_unit_fp(Fp v0,
                                                     Fp v1,
                                                     Fp v2,
                                                     Fp v3,
                                                     const UnitFpGammaPowers& gp,
                                                     ExtField& p_out,
                                                     ExtField& q_out) {
    const Fp a1 = -(v0 + v1);
    const Fp a0 = v0 * v1;
    const Fp b1 = -(v2 + v3);
    const Fp b0 = v2 * v3;

    const Fp c3 = a1 + b1;
    const Fp c2 = a0 + b0 + a1 * b1;
    const Fp c1 = a0 * b1 + a1 * b0;
    const Fp c0 = a0 * b0;

    ExtField q = gp.g4 + gp.g3 * c3 + gp.g2 * c2 + gp.g1 * c1;
    q.c0 += c0;

    const Fp three_c3 = c3 + c3 + c3;
    const Fp two_c2 = c2 + c2;
    ExtField p = gp.four_g3 + gp.g2 * three_c3 + gp.g1 * two_c2;
    p.c0 += c1;

    p_out = p;
    q_out = q;
}

// Multi-leaf build kernel for rebuilt >= 1 (reduce_depth >= 2 -> 4, 8, 16, 32 leaves/thread) on unit_fp.
__global__ __launch_bounds__(256) void logup_gkr_leaf_reduce_multi_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint32_t reduce_depth,
    uint64_t stride_elems,
    uint64_t strip_off,
    size_t strip_take,
    UnitFpGammaPowers gp,
    uint8_t gamma_is_base,
    ExtField* __restrict__ p_out,
    ExtField* __restrict__ q_out,
    uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t num_quads = 1U << (reduce_depth - 2U);

    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t base_row = strip_off + static_cast<uint64_t>(t);
        ExtField acc_p = ExtField::zero();
        ExtField acc_q = ExtField::one();

#pragma unroll 1
        for (uint32_t qi = 0U; qi < num_quads; ++qi) {
            const uint32_t j0 = 4U * qi;
            const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 0U) * stride_elems,
                                                static_cast<size_t>(j0 + 0U) * strip_take + t);
            const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 1U) * stride_elems,
                                                static_cast<size_t>(j0 + 1U) * strip_take + t);
            const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 2U) * stride_elems,
                                                static_cast<size_t>(j0 + 2U) * strip_take + t);
            const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 3U) * stride_elems,
                                                static_cast<size_t>(j0 + 3U) * strip_take + t);
            if (gamma_is_base != 0U &&
                (gp.g1.c0 == v0 || gp.g1.c0 == v1 || gp.g1.c0 == v2 || gp.g1.c0 == v3)) {
                atomicOr(d_pole, 1U);
            }
            ExtField qp, qq;
            dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
            if (qi == 0U) {
                acc_p = qp;
                acc_q = qq;
            } else {
                const ExtField np = acc_p * qq + qp * acc_q;
                acc_q = acc_q * qq;
                acc_p = np;
            }
        }
        p_out[t] = acc_p;
        q_out[t] = acc_q;
    }
}

// Multi-leaf build kernel for rebuilt >= 1 (reduce_depth >= 2) on general segments.
__global__ __launch_bounds__(256) void logup_gkr_leaf_reduce_multi_general_kernel(
    const GpuLogUpColDev* __restrict__ val_cols,
    uint32_t d_col,
    const ExtField* __restrict__ alphas,
    GpuLogUpColDev p_col,
    uint8_t p_is_const_one,
    uint8_t negate_p,
    uint32_t reduce_depth,
    uint64_t stride_elems,
    uint64_t strip_off,
    size_t strip_take,
    ExtField gamma,
    ExtField* __restrict__ p_out,
    ExtField* __restrict__ q_out,
    uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t num_leaves = 1U << reduce_depth;

    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t base_row = strip_off + static_cast<uint64_t>(t);
        ExtField acc_p = ExtField::zero();
        ExtField acc_q = ExtField::one();

#pragma unroll 1
        for (uint32_t j = 0U; j < num_leaves; ++j) {
            const uint64_t row = base_row + static_cast<uint64_t>(j) * stride_elems;
            const size_t spos = static_cast<size_t>(j) * strip_take + t;
            ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
            for (uint32_t c = 1U; c < d_col; ++c) {
                val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
            }
            const ExtField qj = gamma - val;
            if (qj.is_zero()) {
                atomicOr(d_pole, 1U);
            }
            ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
            if (negate_p != 0U) {
                pj = -pj;
            }
            if (j == 0U) {
                acc_p = pj;
                acc_q = qj;
            } else {
                const ExtField np = acc_p * qj + pj * acc_q;
                acc_q = acc_q * qj;
                acc_p = np;
            }
        }
        p_out[t] = acc_p;
        q_out[t] = acc_q;
    }
}

// Fast unit-Fp Q-only strip materializer for k == ell - 1 when S >= 2 (multi-round streamed bottom layer).
__global__ __launch_bounds__(256) void logup_gkr_leaf_strip_q_only_unit_fp_kernel(
    GpuLogUpColDev col0,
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
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i0 + half, elem_take + t);
        ExtField q0 = gamma;
        q0.c0 -= v0;
        ExtField q1 = gamma;
        q1.c0 -= v1;
        q0_out[t] = q0;
        q1_out[t] = q1;
    }
}

// Phase-B rebuilt-layer strip materializer (leaf_depth >= 1) on unit_fp:
// Even stripes 2*j -> (p0, q0), odd stripes 2*j+1 -> (p1, q1), stride = half_k = 2^k.
__global__ __launch_bounds__(256) void logup_gkr_layer_strip_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint32_t leaf_depth,
    uint64_t half_k,
    uint64_t elem_off,
    size_t elem_take,
    UnitFpGammaPowers gp,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t base_row = elem_off + static_cast<uint64_t>(t);
        if (leaf_depth == 1U) {
            {
                const Fp v0 = dev_eval_logup_col_fp(col0, base_row, t);
                const Fp v1 = dev_eval_logup_col_fp(col0, base_row + 2ULL * half_k, 2ULL * elem_take + t);
                const Fp s = v0 + v1;
                const Fp pr = v0 * v1;
                ExtField po = gp.two_g1;
                po.c0 -= s;
                ExtField qo = gp.g2 - gp.g1 * s;
                qo.c0 += pr;
                p0_out[t] = po;
                q0_out[t] = qo;
            }
            {
                const Fp v0 = dev_eval_logup_col_fp(col0, base_row + half_k, elem_take + t);
                const Fp v1 = dev_eval_logup_col_fp(col0, base_row + 3ULL * half_k, 3ULL * elem_take + t);
                const Fp s = v0 + v1;
                const Fp pr = v0 * v1;
                ExtField po = gp.two_g1;
                po.c0 -= s;
                ExtField qo = gp.g2 - gp.g1 * s;
                qo.c0 += pr;
                p1_out[t] = po;
                q1_out[t] = qo;
            }
        } else {
            const uint32_t num_quads = 1U << (leaf_depth - 2U);
            {
                ExtField acc_p = ExtField::zero();
                ExtField acc_q = ExtField::one();
#pragma unroll 1
                for (uint32_t qi = 0U; qi < num_quads; ++qi) {
                    const uint32_t s0 = 8U * qi;
                    const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 0U) * half_k,
                                                        static_cast<size_t>(s0 + 0U) * elem_take + t);
                    const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 2U) * half_k,
                                                        static_cast<size_t>(s0 + 2U) * elem_take + t);
                    const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 4U) * half_k,
                                                        static_cast<size_t>(s0 + 4U) * elem_take + t);
                    const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 6U) * half_k,
                                                        static_cast<size_t>(s0 + 6U) * elem_take + t);
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
                    if (qi == 0U) {
                        acc_p = qp;
                        acc_q = qq;
                    } else {
                        const ExtField np = acc_p * qq + qp * acc_q;
                        acc_q = acc_q * qq;
                        acc_p = np;
                    }
                }
                p0_out[t] = acc_p;
                q0_out[t] = acc_q;
            }
            {
                ExtField acc_p = ExtField::zero();
                ExtField acc_q = ExtField::one();
#pragma unroll 1
                for (uint32_t qi = 0U; qi < num_quads; ++qi) {
                    const uint32_t s0 = 8U * qi + 1U;
                    const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 0U) * half_k,
                                                        static_cast<size_t>(s0 + 0U) * elem_take + t);
                    const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 2U) * half_k,
                                                        static_cast<size_t>(s0 + 2U) * elem_take + t);
                    const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 4U) * half_k,
                                                        static_cast<size_t>(s0 + 4U) * elem_take + t);
                    const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 6U) * half_k,
                                                        static_cast<size_t>(s0 + 6U) * elem_take + t);
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
                    if (qi == 0U) {
                        acc_p = qp;
                        acc_q = qq;
                    } else {
                        const ExtField np = acc_p * qq + qp * acc_q;
                        acc_q = acc_q * qq;
                        acc_p = np;
                    }
                }
                p1_out[t] = acc_p;
                q1_out[t] = acc_q;
            }
        }
    }
}

// Phase-B rebuilt-layer strip materializer (leaf_depth >= 1) on general segments.
__global__ __launch_bounds__(256) void logup_gkr_layer_strip_general_kernel(
    const GpuLogUpColDev* __restrict__ val_cols,
    uint32_t d_col,
    const ExtField* __restrict__ alphas,
    GpuLogUpColDev p_col,
    uint8_t p_is_const_one,
    uint8_t negate_p,
    uint32_t leaf_depth,
    uint64_t half_k,
    uint64_t elem_off,
    size_t elem_take,
    ExtField gamma,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t leaves_per_child = 1U << leaf_depth;

    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t base_row = elem_off + static_cast<uint64_t>(t);
        {
            ExtField acc_p = ExtField::zero();
            ExtField acc_q = ExtField::one();
#pragma unroll 1
            for (uint32_t j = 0U; j < leaves_per_child; ++j) {
                const uint32_t s = 2U * j;
                const uint64_t row = base_row + static_cast<uint64_t>(s) * half_k;
                const size_t spos = static_cast<size_t>(s) * elem_take + t;
                ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
                for (uint32_t c = 1U; c < d_col; ++c) {
                    val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
                }
                const ExtField qj = gamma - val;
                ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
                if (negate_p != 0U) pj = -pj;
                if (j == 0U) {
                    acc_p = pj;
                    acc_q = qj;
                } else {
                    const ExtField np = acc_p * qj + pj * acc_q;
                    acc_q = acc_q * qj;
                    acc_p = np;
                }
            }
            p0_out[t] = acc_p;
            q0_out[t] = acc_q;
        }
        {
            ExtField acc_p = ExtField::zero();
            ExtField acc_q = ExtField::one();
#pragma unroll 1
            for (uint32_t j = 0U; j < leaves_per_child; ++j) {
                const uint32_t s = 2U * j + 1U;
                const uint64_t row = base_row + static_cast<uint64_t>(s) * half_k;
                const size_t spos = static_cast<size_t>(s) * elem_take + t;
                ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
                for (uint32_t c = 1U; c < d_col; ++c) {
                    val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
                }
                const ExtField qj = gamma - val;
                ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
                if (negate_p != 0U) pj = -pj;
                if (j == 0U) {
                    acc_p = pj;
                    acc_q = qj;
                } else {
                    const ExtField np = acc_p * qj + pj * acc_q;
                    acc_q = acc_q * qj;
                    acc_p = np;
                }
            }
            p1_out[t] = acc_p;
            q1_out[t] = acc_q;
        }
    }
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

// Q-only general leaf-strip materializer when p0 == p1 == 1 and d_col >= 2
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
// resident with pinned upload when small/broadcast, streamed in strips when uncached & huge!)
// Supports jagged zero-padded trailing slices where host_src.{fp,ext}_data.size() < logical_sub_sz!
struct DeviceLogUpColHolder {
    GpuLogUpColSource host_src{};
    DeviceBuf<Fp> d_fp;
    DeviceBuf<ExtField> d_ext;
    DeviceBuf<ExtField> d_kron_lo;
    DeviceBuf<ExtField> d_kron_hi;
    const Fp* cached_fp_ptr = nullptr;
    const ExtField* cached_ext_ptr = nullptr;
    bool is_cached = false;
    uint8_t stream_mode = 0U;  // 0=resident/cached, 1=full-streamed, 2=half-streamed (depends on low ell-1 bits)
    uint32_t ell = 0U;
    uint64_t logical_sub_sz = 0ULL;

    template <typename T>
    static void copy_padded_strip_async(T* dst,
                                        std::span<const T> host_span,
                                        uint64_t start_idx,
                                        size_t take,
                                        IopGpuContext& ctx,
                                        const char* what) {
        const size_t avail = (start_idx < static_cast<uint64_t>(host_span.size()))
                                 ? std::min<size_t>(take, host_span.size() - static_cast<size_t>(start_idx))
                                 : 0ULL;
        if (avail > 0ULL) {
            ctx.upload_host_to_dev(dst, host_span.data() + static_cast<size_t>(start_idx), avail * sizeof(T), false);
        }
        if (avail < take) {
            check_cuda(cudaMemsetAsync(dst + avail, 0, (take - avail) * sizeof(T), ctx.stream), what);
        }
    }

    void init(const GpuLogUpColSource& s,
              uint32_t tree_ell,
              bool allow_full_resident,
              size_t max_strip_take,
              IopGpuContext& ctx) {
        host_src = s;
        ell = tree_ell;
        logical_sub_sz = 1ULL << host_popcount_u64(s.bit_dep_mask);
        cached_fp_ptr = nullptr;
        cached_ext_ptr = nullptr;
        is_cached = false;
        stream_mode = 0U;

        if (s.col_mode == 1U) {
            ARCHZKP_CHECK(!s.kron_eq_lo.empty() && !s.kron_eq_hi.empty() && is_pow2_u64(s.kron_eq_lo.size()));
            d_kron_lo.alloc(s.kron_eq_lo.size(), "malloc logup kron_lo");
            d_kron_hi.alloc(s.kron_eq_hi.size(), "malloc logup kron_hi");
            ctx.upload_host_to_dev(d_kron_lo.get(), s.kron_eq_lo.data(), s.kron_eq_lo.size() * sizeof(ExtField), false);
            ctx.upload_host_to_dev(d_kron_hi.get(), s.kron_eq_hi.data(), s.kron_eq_hi.size() * sizeof(ExtField), false);
            return;
        }
        if (s.col_mode == 2U) {
            return;
        }
        if (s.is_fp) {
            if (s.fp_data.size() <= static_cast<size_t>(logical_sub_sz)) {
                cached_fp_ptr = ctx.lookup_cached_dev_ptr(s.fp_data.data(), s.fp_data.size());
                if (cached_fp_ptr != nullptr) {
                    is_cached = true;
                    return;
                }
            }
        } else {
            if (s.ext_data.size() <= static_cast<size_t>(logical_sub_sz)) {
                cached_ext_ptr = ctx.lookup_cached_dev_ptr(s.ext_data.data(), s.ext_data.size());
                if (cached_ext_ptr != nullptr) {
                    is_cached = true;
                    return;
                }
            }
        }

        const uint64_t full_mask = (tree_ell >= 64U) ? ~0ULL : ((1ULL << tree_ell) - 1ULL);
        const uint64_t half_lo_mask = (tree_ell >= 1U) ? ((1ULL << (tree_ell - 1U)) - 1ULL) : 0ULL;
        const bool is_full = (s.bit_dep_mask == full_mask);
        const bool is_half_lo = (tree_ell >= 1U && s.bit_dep_mask == half_lo_mask);
        if (is_full && !allow_full_resident) {
            stream_mode = 1U;
            if (s.is_fp) {
                d_fp.alloc(2ULL * max_strip_take, "malloc logup strip col fp");
            } else {
                d_ext.alloc(2ULL * max_strip_take, "malloc logup strip col ext");
            }
        } else if (is_half_lo && !allow_full_resident) {
            stream_mode = 2U;
            if (s.is_fp) {
                d_fp.alloc(max_strip_take, "malloc logup half-strip col fp");
            } else {
                d_ext.alloc(max_strip_take, "malloc logup half-strip col ext");
            }
        } else {
            stream_mode = 0U;
            if (s.is_fp) {
                d_fp.alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col fp");
                copy_padded_strip_async(d_fp.get(), s.fp_data, 0ULL, static_cast<size_t>(logical_sub_sz),
                                        ctx, "memset logup res col fp");
            } else {
                d_ext.alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col ext");
                copy_padded_strip_async(d_ext.get(), s.ext_data, 0ULL, static_cast<size_t>(logical_sub_sz),
                                        ctx, "memset logup res col ext");
            }
        }
    }

    GpuLogUpColDev prepare_multi_strip(uint64_t stride_elems,
                                       uint32_t num_stripes,
                                       uint64_t off,
                                       size_t take,
                                       IopGpuContext& ctx) {
        GpuLogUpColDev dev{};
        dev.scale = host_src.scale;
        dev.shift = host_src.shift;
        dev.pair_scale = host_src.pair_scale;
        dev.pair_shift = host_src.pair_shift;
        dev.pair_ext_scale0 = host_src.pair_ext_scale0;
        dev.pair_ext_scale1 = host_src.pair_ext_scale1;
        dev.half_mask = (ell >= 1U) ? (1ULL << (ell - 1U)) : 0ULL;
        dev.is_fp = host_src.is_fp ? 1U : 0U;
        dev.has_msb_pair = host_src.has_msb_pair;
        dev.col_mode = host_src.col_mode;

        if (host_src.col_mode == 1U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.kron_lo_ptr = d_kron_lo.get();
            dev.kron_hi_ptr = d_kron_hi.get();
            dev.kron_lo_mask = host_src.kron_eq_lo.size() - 1ULL;
            dev.kron_m_lo = host_src.kron_m_lo;
            return dev;
        }
        if (host_src.col_mode == 2U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            return dev;
        }
        if (is_cached) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = cached_fp_ptr;
            dev.ext_ptr = cached_ext_ptr;
            dev.valid_len = host_src.is_fp ? static_cast<uint64_t>(host_src.fp_data.size())
                                           : static_cast<uint64_t>(host_src.ext_data.size());
            return dev;
        }
        if (stream_mode == 1U) {
            dev.is_strip_contig = 1U;
            dev.valid_len = ~0ULL;
            const size_t tot = static_cast<size_t>(num_stripes) * take;
            if (host_src.is_fp) {
                d_fp.ensure(tot, "ensure logup multi-strip col fp");
                for (uint32_t s = 0U; s < num_stripes; ++s) {
                    copy_padded_strip_async(
                        d_fp.get() + static_cast<size_t>(s) * take,
                        host_src.fp_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, "memset logup multi-strip fp");
                }
                dev.fp_ptr = d_fp.get();
            } else {
                d_ext.ensure(tot, "ensure logup multi-strip col ext");
                for (uint32_t s = 0U; s < num_stripes; ++s) {
                    copy_padded_strip_async(
                        d_ext.get() + static_cast<size_t>(s) * take,
                        host_src.ext_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, "memset logup multi-strip ext");
                }
                dev.ext_ptr = d_ext.get();
            }
        } else if (stream_mode == 2U) {
            ARCHZKP_CHECK(num_stripes >= 2U && (num_stripes & 1U) == 0U);
            const uint32_t half_stripes = num_stripes >> 1U;
            const size_t tot = static_cast<size_t>(half_stripes) * take;
            dev.is_strip_contig = 2U;
            dev.strip_take = tot;
            dev.valid_len = ~0ULL;
            if (host_src.is_fp) {
                d_fp.ensure(tot, "ensure logup half-strip col fp");
                for (uint32_t s = 0U; s < half_stripes; ++s) {
                    copy_padded_strip_async(
                        d_fp.get() + static_cast<size_t>(s) * take,
                        host_src.fp_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, "memset logup half-strip fp");
                }
                dev.fp_ptr = d_fp.get();
            } else {
                d_ext.ensure(tot, "ensure logup half-strip col ext");
                for (uint32_t s = 0U; s < half_stripes; ++s) {
                    copy_padded_strip_async(
                        d_ext.get() + static_cast<size_t>(s) * take,
                        host_src.ext_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, "memset logup half-strip ext");
                }
                dev.ext_ptr = d_ext.get();
            }
        } else {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = d_fp.get();
            dev.ext_ptr = d_ext.get();
            dev.valid_len = ~0ULL;
        }
        return dev;
    }

    GpuLogUpColDev prepare_strip(uint64_t half, uint64_t off, size_t take, IopGpuContext& ctx) {
        return prepare_multi_strip(half, 2U, off, take, ctx);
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
    UnitFpGammaPowers gamma_pows{};
    uint8_t gamma_is_base = 0U;

    std::vector<DeviceLogUpColHolder> val_holders;
    DeviceLogUpColHolder p_holder;
    DeviceBuf<GpuLogUpColDev> d_val_devs;
    DeviceBuf<ExtField> d_alphas;

    void init(const GpuLogUpSegmentSource& src,
              bool allow_full_resident,
              size_t max_strip_take,
              uint64_t reserved_tree_vram,
              IopGpuContext& ctx) {
        ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
        ARCHZKP_CHECK(!src.val_cols.empty() && src.val_cols.size() <= 16U);
        num_rows = src.num_rows;
        ell = log2_exact_u64(num_rows);
        negate_p = src.negate_p;
        p_is_const_one = src.p_is_const_one;
        is_unit_p = (p_is_const_one && !negate_p);
        gamma = src.gamma;
        gamma_pows = make_unit_fp_gamma_powers(gamma);
        two_gamma = gamma_pows.two_g1;
        gamma2 = gamma_pows.g2;
        gamma_is_base = (gamma.c1.v == 0ULL && gamma.c2.v == 0ULL) ? 1U : 0U;
        is_unit_fp_fast = (is_unit_p && src.val_cols.size() == 1U &&
                           (src.val_cols[0].is_fp || src.val_cols[0].col_mode == 2U));

        // Count ONLY uncached source bytes against available headroom beyond the tree arena.
        auto col_uncached_bytes = [&](const GpuLogUpColSource& c) -> uint64_t {
            if (c.col_mode == 1U) return (c.kron_eq_lo.size() + c.kron_eq_hi.size()) * sizeof(ExtField);
            if (c.col_mode == 2U) return 0ULL;
            const uint64_t logical_sz = 1ULL << host_popcount_u64(c.bit_dep_mask);
            if (c.is_fp) {
                if (c.fp_data.size() <= static_cast<size_t>(logical_sz) &&
                    ctx.lookup_cached_dev_ptr(c.fp_data.data(), c.fp_data.size()) != nullptr) {
                    return 0ULL;
                }
                return logical_sz * sizeof(Fp);
            }
            if (c.ext_data.size() <= static_cast<size_t>(logical_sz) &&
                ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) != nullptr) {
                return 0ULL;
            }
            return logical_sz * sizeof(ExtField);
        };
        uint64_t uncached_src_bytes = 0ULL;
        for (const auto& vc : src.val_cols) uncached_src_bytes += col_uncached_bytes(vc);
        if (!p_is_const_one) uncached_src_bytes += col_uncached_bytes(src.p_col);

        bool keep_res = false;
        if (allow_full_resident) {
            if (uncached_src_bytes <= (256ULL << 20)) {
                const uint64_t eff_free = cuda_iop_effective_free_vram_bytes();
                const uint64_t need_b = reserved_tree_vram + uncached_src_bytes + (512ULL << 20);
                keep_res = (eff_free >= need_b);
            } else if (uncached_src_bytes <= (12ULL << 30)) {
                const uint64_t eff_free = cuda_iop_effective_free_vram_bytes();
                const uint64_t need_b = reserved_tree_vram + uncached_src_bytes + (2ULL << 30);
                keep_res = (eff_free >= need_b);
            }
        }

        any_streamed = false;
        val_holders.resize(src.val_cols.size());
        for (size_t c = 0; c < src.val_cols.size(); ++c) {
            val_holders[c].init(src.val_cols[c], ell, keep_res, max_strip_take, ctx);
            if (val_holders[c].stream_mode != 0U) any_streamed = true;
        }
        if (!p_is_const_one) {
            p_holder.init(src.p_col, ell, keep_res, max_strip_take, ctx);
            if (p_holder.stream_mode != 0U) any_streamed = true;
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

    // Build pass for arbitrary reduce_depth = rebuilt + 1 in [1 .. 5]:
    // Reduces 2^reduce_depth stride-separated leaves directly into layer (ell - reduce_depth).
    void launch_leaf_reduce_depth_strip(uint32_t reduce_depth,
                                        uint64_t off,
                                        size_t take,
                                        ExtField* d_p_out,
                                        ExtField* d_q_out,
                                        uint32_t* d_pole,
                                        IopGpuContext& ctx) {
        ARCHZKP_CHECK(reduce_depth >= 1U && reduce_depth <= ell);
        if (reduce_depth == 1U) {
            launch_leaf_reduce_strip(off, take, d_p_out, d_q_out, d_pole, ctx);
            return;
        }
        const uint64_t stride_elems = num_rows >> reduce_depth;
        const uint32_t num_stripes = 1U << reduce_depth;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 =
                val_holders[0].prepare_multi_strip(stride_elems, num_stripes, off, take, ctx);
            logup_gkr_leaf_reduce_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                dev0, reduce_depth, stride_elems, off, take, gamma_pows, gamma_is_base, d_p_out, d_q_out, d_pole);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_multi_unit_fp_kernel");
            return;
        }
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_multi_strip(stride_elems, num_stripes, off, take, ctx);
        }
        check_cuda(cudaMemcpyAsync(d_val_devs.get(), h_devs.data(),
                                   h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup multi d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_multi_strip(stride_elems, num_stripes, off, take, ctx);
        }
        logup_gkr_leaf_reduce_multi_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, reduce_depth, stride_elems, off, take, gamma,
            d_p_out, d_q_out, d_pole);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_multi_general_kernel");
    }

    void launch_leaf_strip_q_only_materialize(uint64_t elem_off,
                                              size_t elem_take,
                                              ExtField* d_q0,
                                              ExtField* d_q1,
                                              IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((elem_take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, elem_off, elem_take, ctx);
            logup_gkr_leaf_strip_q_only_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                dev0, half, elem_off, elem_take, gamma, d_q0, d_q1);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_q_only_unit_fp_kernel");
            return;
        }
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

    // Materialize a strip of layer (k + 1) children (leaf_depth = ell - 1 - k >= 1) directly from raw leaves!
    void launch_layer_strip_materialize(uint32_t k,
                                        uint32_t leaf_depth,
                                        uint64_t elem_off,
                                        size_t elem_take,
                                        ExtField* d_p0,
                                        ExtField* d_q0,
                                        ExtField* d_p1,
                                        ExtField* d_q1,
                                        IopGpuContext& ctx) {
        ARCHZKP_CHECK(leaf_depth >= 1U && k + 1U + leaf_depth == ell);
        const uint64_t half_k = 1ULL << k;
        const uint32_t num_stripes = 1U << (leaf_depth + 1U);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((elem_take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 =
                val_holders[0].prepare_multi_strip(half_k, num_stripes, elem_off, elem_take, ctx);
            logup_gkr_layer_strip_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                dev0, leaf_depth, half_k, elem_off, elem_take, gamma_pows, d_p0, d_q0, d_p1, d_q1);
            check_cuda(cudaGetLastError(), "logup_gkr_layer_strip_unit_fp_kernel");
            return;
        }
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_multi_strip(half_k, num_stripes, elem_off, elem_take, ctx);
        }
        check_cuda(cudaMemcpyAsync(d_val_devs.get(), h_devs.data(),
                                   h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup layer strip d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_multi_strip(half_k, num_stripes, elem_off, elem_take, ctx);
        }
        logup_gkr_layer_strip_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, leaf_depth, half_k, elem_off, elem_take, gamma,
            d_p0, d_q0, d_p1, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_layer_strip_general_kernel");
    }
};

// ============================================================================
// GPU LogUp* Pushforward & Generalized Multi-Round Jagged Sum-Check Kernels
// ============================================================================

__device__ __forceinline__ void dev_atomic_add_fp(uint64_t* addr, Fp delta) {
    if (delta.v == 0ULL) return;
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old_val = *uaddr;
    while (true) {
        const Fp next_fp = Fp::from_raw_unchecked(static_cast<uint64_t>(old_val)) + delta;
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next_fp.v));
        if (old_val == assumed) break;
    }
}

__global__ __launch_bounds__(256) void logup_star_pushforward_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    ExtField beta,
    uint64_t table_size,
    ExtField* __restrict__ m_push,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t local_i = gid; local_i < count; local_i += stride) {
        Fp k_fp = idx1[local_i] * scale1 + shift;
        if (idx2 != nullptr) {
            k_fp += idx2[local_i] * scale2;
        }
        const uint64_t k = k_fp.v;
        if (k >= table_size) {
            atomicOr(d_oob, 1U);
            continue;
        }
        const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
        const ExtField w = beta * (eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo]);
        const uint32_t kb = static_cast<uint32_t>(k);

        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, kb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        ExtField sum = w;
        unsigned rem = peers & ~(1U << leader);
        while (rem != 0U) {
            const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
            const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
            const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
            const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
            if (lane == leader) {
                sum.c0 += Fp::from_raw_unchecked(r0);
                sum.c1 += Fp::from_raw_unchecked(r1);
                sum.c2 += Fp::from_raw_unchecked(r2);
            }
            rem &= (rem - 1U);
        }
        if (lane == leader) {
            dev_atomic_add_fp(&m_push[kb].c0.v, sum.c0);
            dev_atomic_add_fp(&m_push[kb].c1.v, sum.c1);
            dev_atomic_add_fp(&m_push[kb].c2.v, sum.c2);
        }
    }
}

__global__ __launch_bounds__(128) void logup_star_pushforward_warp_priv_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    uint64_t table_size,
    ExtField* __restrict__ priv_tables,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const uint64_t warp_gid = static_cast<uint64_t>(blockIdx.x) * 4ULL + static_cast<uint64_t>(threadIdx.x >> 5U);
    ExtField* __restrict__ my_tbl = priv_tables + warp_gid * table_size;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const size_t warp_base_gid = gid & ~size_t(31);
    const size_t count_aligned = (count + 31ULL) & ~size_t(31);

    for (size_t base_i = warp_base_gid; base_i < count_aligned; base_i += stride) {
        const size_t local_i = base_i + lane;
        bool valid = (local_i < count);
        uint32_t kb = 0U;
        ExtField w = ExtField::zero();
        if (valid) {
            Fp k_fp = idx1[local_i] * scale1 + shift;
            if (idx2 != nullptr) {
                k_fp += idx2[local_i] * scale2;
            }
            const uint64_t k = k_fp.v;
            if (k >= table_size) {
                atomicOr(d_oob, 1U);
                valid = false;
            } else {
                const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
                w = eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo];
                kb = static_cast<uint32_t>(k);
            }
        }

        const unsigned valid_mask = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned peers = __match_any_sync(valid_mask, kb);
            const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
            ExtField sum = w;
            unsigned rem = peers & ~(1U << leader);
            while (rem != 0U) {
                const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
                const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
                const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
                const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
                if (lane == leader) {
                    sum.c0 += Fp::from_raw_unchecked(r0);
                    sum.c1 += Fp::from_raw_unchecked(r1);
                    sum.c2 += Fp::from_raw_unchecked(r2);
                }
                rem &= (rem - 1U);
            }
            if (lane == leader) {
                ExtField cur = my_tbl[kb];
                cur += sum;
                my_tbl[kb] = cur;
            }
        }
        __syncwarp(0xFFFFFFFFU);
    }
}

__global__ __launch_bounds__(256) void reduce_ext_replicas_kernel(
    ExtField* __restrict__ priv_tables,
    uint64_t table_size,
    uint32_t num_replicas) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (uint64_t k = gid; k < table_size; k += stride) {
        ExtField acc = priv_tables[k];
        for (uint32_t r = 1U; r < num_replicas; ++r) {
            acc += priv_tables[static_cast<uint64_t>(r) * table_size + k];
        }
        priv_tables[k] = acc;
    }
}

__global__ __launch_bounds__(256) void jagged_scatter_1d_kernel(
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint64_t lo_mask,
    uint32_t m_lo,
    uint64_t u_lo,
    uint64_t dst_base,
    uint64_t count,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t off = gid; off < count; off += stride) {
        const uint64_t u = u_lo + static_cast<uint64_t>(off);
        const ExtField eh = eq_hi[u >> m_lo];
        if (!eh.is_zero()) {
            w_out[dst_base + off] += eh * eq_lo[u & lo_mask];
        }
    }
}

__global__ __launch_bounds__(256) void jagged_scatter_2d_kernel(
    const ExtField* __restrict__ eq_rows,
    const ExtField* __restrict__ eq_clo,
    const ExtField* __restrict__ eq_chi,
    uint64_t clo_mask,
    uint32_t m_lo,
    uint64_t t_start,
    uint64_t row_len_2d,
    uint64_t row_lo,
    uint64_t row_hi,
    uint64_t chunk_start,
    uint64_t chunk_end,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = row_lo + static_cast<uint64_t>(blockIdx.y); row < row_hi;
         row += static_cast<uint64_t>(gridDim.y)) {
        const uint64_t r_start = t_start + row * row_len_2d;
        const uint64_t r_end = r_start + row_len_2d;
        if (r_end <= chunk_start || r_start >= chunk_end) continue;
        const uint64_t v_lo = (chunk_start > r_start) ? (chunk_start - r_start) : 0ULL;
        const uint64_t v_hi = (r_end < chunk_end) ? row_len_2d : (chunk_end - r_start);
        const uint64_t count = v_hi - v_lo;
        const ExtField row_sc = eq_rows[row];
        if (row_sc.is_zero()) continue;
        for (size_t off = gid; off < count; off += stride) {
            const uint64_t v = v_lo + static_cast<uint64_t>(off);
            const ExtField w = row_sc * (eq_clo[v & clo_mask] * eq_chi[v >> m_lo]);
            const size_t dst = static_cast<size_t>((r_start + v) - chunk_start);
            w_out[dst] += w;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_accum_block_sums_kernel(
    const ExtField* __restrict__ block_out,
    unsigned num_blocks,
    ExtField* __restrict__ accum_3) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += blockDim.x) {
        a0 += block_out[3U * b + 0U];
        a1 += block_out[3U * b + 1U];
        a2 += block_out[3U * b + 2U];
    }

    a0 = dev_warp_reduce_ext(a0);
    a1 = dev_warp_reduce_ext(a1);
    a2 = dev_warp_reduce_ext(a2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, a0);
        dev_store_smem_ext(s_f1, warp, a1);
        dev_store_smem_ext(s_f2, warp, a2);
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
            accum_3[0] += b0;
            accum_3[1] += b1;
            accum_3[2] += b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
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

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const Fp d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += w0 * d0;
        acc1 += w1 * d1;
        acc2 += w2 * d2;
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
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_out[i] = ExtField(d0) + gamma * (d1 - d0);
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

// Fused multi-round Jagged Sum-Check evaluator for round r in [1 .. 6] directly from (D_fp, W_ext) strip!
// Folds 2^r consecutive elements per side by precomputed eq(g_0..g_{r-1}) in SMEM (0 d_tmp buffers, 0 spills!).
__global__ __launch_bounds__(256) void jagged_sc_eval_folded_r_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[128 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t p = gid; p < pair_count; p += stride) {
        const size_t base0 = (2ULL * p) << fold_bits;
        const size_t base1 = base0 + static_cast<size_t>(m);

        ExtField d0 = ExtField::zero();
        ExtField d1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const Fp v = d_fp[idx0];
                if (v.v != 0ULL) d0 += ew * v;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
                const Fp v = d_fp[idx1];
                if (v.v != 0ULL) d1 += ew * v;
            }
        }

        ExtField w0 = ExtField::zero();
        ExtField w1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const ExtField v = w_ext[idx0];
                if (!v.is_zero()) w0 += ew * v;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
                const ExtField v = w_ext[idx1];
                if (!v.is_zero()) w1 += ew * v;
            }
        }

        acc0 += d0 * w0;
        acc1 += d1 * w1;
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w2 = (w1 + w1) - w0;
        acc2 += d2 * w2;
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
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

// Fused multi-round Jagged Sum-Check fold kernel for r_s in [2 .. 7] (folds 2^{r_s} elems -> 1 in registers, 0 spills!).
__global__ __launch_bounds__(256) void jagged_sc_fold_r_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t out_count,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    __shared__ uint64_t s_w[128 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t q = gid; q < out_count; q += stride) {
        const size_t base = q << fold_bits;
        {
            ExtField acc = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const size_t idx = base + static_cast<size_t>(j);
                if (idx < len) {
                    const Fp v = d_fp[idx];
                    if (v.v != 0ULL) acc += dev_load_smem_ext(s_w, j) * v;
                }
            }
            d_out[q] = acc;
        }
        {
            ExtField acc = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const size_t idx = base + static_cast<size_t>(j);
                if (idx < len) {
                    const ExtField v = w_ext[idx];
                    if (!v.is_zero()) acc += dev_load_smem_ext(s_w, j) * v;
                }
            }
            w_out[q] = acc;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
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

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += d0 * w0;
        acc1 += d1 * w1;
        acc2 += d2 * w2;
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
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        d_out[i] = d0 + gamma * (d1 - d0);
    }
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

}  // namespace

// ============================================================================
// Public Scratch Release, VRAM Query, and ScopedGpuTreeDataCache / SpanCache
// ============================================================================

void cuda_iop_release_scratch() noexcept {
    iop_ctx().release_scratch();
}

uint64_t cuda_iop_effective_free_vram_bytes() noexcept {
    const auto& ctx = iop_ctx();
    const size_t reclaim = ctx.arena_in_use ? 0ULL : ctx.arena_cap;
    return static_cast<uint64_t>(cuda_query_free_vram_bytes_with_reclaim(reclaim));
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

// Backward-compatible ScopedGpuFpSpanCache wired directly into IopGpuContext::cached_ranges
ScopedGpuFpSpanCache::ScopedGpuFpSpanCache(std::span<const Fp> host_fp, const Fp* existing_dev_ptr) {
    if (host_fp.empty()) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t bytes = host_fp.size() * sizeof(Fp);
    const Fp* dev_ptr = existing_dev_ptr;
    if (dev_ptr == nullptr) {
        if (host_fp.size() < (1ULL << 20)) return;
        const uint64_t headroom =
            (bytes >= (32ULL << 30)) ? (54ULL << 30) : ((bytes >= (1ULL << 30)) ? (32ULL << 30) : (2ULL << 30));
        if (cuda_iop_effective_free_vram_bytes() < static_cast<uint64_t>(bytes) + headroom) return;
        if (!ctx.arena_in_use && ctx.d_arena != nullptr) {
            size_t free_b = 0, total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            if (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(bytes) + headroom) {
                ctx.release_scratch();
            }
        }
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        owned_dev_ = static_cast<Fp*>(ptr);
        try {
            ctx.upload_host_to_dev(owned_dev_, host_fp.data(), bytes, /*sync_after=*/true);
        } catch (...) {
            (void)cudaFree(owned_dev_);
            owned_dev_ = nullptr;
            throw;
        }
        dev_ptr = owned_dev_;
    }
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_fp.data());
    ctx.cached_ranges.push_back(CachedRange{h_beg, h_beg + bytes, reinterpret_cast<uintptr_t>(dev_ptr), sizeof(Fp)});
    slot_idx_ = static_cast<int>(reinterpret_cast<uintptr_t>(dev_ptr) & 0x7FFFFFFFU);
    // Keep dev_ptr stored in owned_dev_ only when owned; remember host_beg via release lookup on dev_ptr:
    if (owned_dev_ == nullptr) {
        // Store borrowed pointer tag safely inside active_ (remove by matching host_begin on release is handled via
        // ScopedGpuTreeDataCache in new callers; for borrowed ScopedGpuFpSpanCache we remove the last matching range).
        slot_idx_ = static_cast<int>(ctx.cached_ranges.size() - 1U);
    }
    active_ = true;
}

ScopedGpuFpSpanCache::~ScopedGpuFpSpanCache() {
    release();
}

void ScopedGpuFpSpanCache::release() noexcept {
    if (!active_) return;
    auto& ctx = iop_ctx();
    if (ctx.initialized && ctx.stream != nullptr) {
        (void)cudaStreamSynchronize(ctx.stream);
    }
    if (owned_dev_ != nullptr) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(owned_dev_);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
        (void)cudaFree(owned_dev_);
        owned_dev_ = nullptr;
    } else if (slot_idx_ >= 0 && static_cast<size_t>(slot_idx_) < ctx.cached_ranges.size()) {
        ctx.cached_ranges.erase(ctx.cached_ranges.begin() + slot_idx_);
    }
    slot_idx_ = -1;
    active_ = false;
}

// ============================================================================
// Stateless CUDA IOP Entrypoints (Warp-Shuffle & GPU Final Reduction)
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
// GPU-Resident + Multi-Round Streaming CudaZeroCheckSession (ell <= 36, 0 B spills)
// ============================================================================

struct CudaZeroCheckSession::Impl {
    struct DevCol {
        uint64_t mask = 0ULL;
        size_t init_len = 0;
        size_t cur_len = 0;
        size_t strip_len = 0;
        uint32_t s_bits = 0U;
        uint32_t first_s_bit = 64U;
        bool is_fp = false;
        bool is_streamed_host = false;
        uint8_t cur_bank = 0U;  // 0 = init_fp_ptr / init_ext_ptr, 1 = buf_a, 2 = buf_b
        const Fp* host_fp_ptr = nullptr;
        const ExtField* host_ext_ptr = nullptr;
        const Fp* init_fp_ptr = nullptr;
        const ExtField* init_ext_ptr = nullptr;
        Fp* d_strip_raw_fp = nullptr;
        ExtField* d_strip_raw_ext = nullptr;
        ExtField* d_strip_fold = nullptr;
        ExtField* buf_a = nullptr;
        ExtField* buf_b = nullptr;
        uint64_t last_hi_idx = UINT64_MAX;

        const ExtField* cur_ext_ptr() const noexcept {
            if (cur_bank == 1U) return buf_a;
            if (cur_bank == 2U) return buf_b;
            return init_ext_ptr;
        }
    };

    uint32_t ell = 0U;
    uint32_t degree = 1U;
    uint32_t stream_rounds = 0U;  // 0 = fully resident, 1..kMaxStreamRounds = strip-streamed early rounds
    uint32_t strip_bits = 0U;
    bool is_eq_mode = false;
    bool has_tau = false;
    bool prog_is_pure_fp = false;
    bool prog_is_horner_fp = false;
    uint32_t prog_len = 0U;
    uint32_t fp_prog_len = 0U;
    uint32_t num_horner_weights = 0U;
    std::array<ExtField, CudaZeroCheckSession::kMaxStreamRounds> saved_gammas{};

    std::vector<DevCol> priv_cols;
    std::vector<DevCol> pub_cols;

    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* slab_base = nullptr;

    GpuZcColMeta* d_priv_meta = nullptr;
    GpuZcColMeta* d_pub_meta = nullptr;
    GpuPolyInst* d_prog = nullptr;
    GpuPolyInstFp* d_fp_prog = nullptr;
    ExtField* d_horner_weights = nullptr;
    ExtField* d_tau_local = nullptr;
    ExtField* d_col_fold_w = nullptr;  // (n_priv + n_pub) * 64 ExtFields for streamed multi-round folding

    std::vector<GpuZcColMeta> h_priv_meta;
    std::vector<GpuZcColMeta> h_pub_meta;

    ~Impl() {
        iop_ctx().release_arena(borrowed_arena);
    }

    static uint32_t choose_strip_bits(uint32_t ell_in,
                                      uint32_t S,
                                      std::span<const GpuZeroCheckColInput> priv,
                                      std::span<const GpuZeroCheckColInput> pub,
                                      bool force_small_strips,
                                      const IopGpuContext& ctx) noexcept {
        if (S == 0U) return ell_in;
        const uint32_t min_sb = std::min<uint32_t>(ell_in, std::max<uint32_t>(S + 1U, (ell_in + S) / 2U));
        if (force_small_strips && ell_in <= 16U) {
            return min_sb;
        }
        const uint64_t low_s_mask = (1ULL << S) - 1ULL;
        uint32_t sb = std::min<uint32_t>(ell_in, 22U);
        while (sb > min_sb) {
            const uint64_t low_sb_mask = (sb >= 64U) ? ~0ULL : ((1ULL << sb) - 1ULL);
            uint64_t strip_bytes = 0ULL;
            auto acc_strip = [&](const GpuZeroCheckColInput& c) {
                const uint64_t s_m = c.bit_dep_mask & low_s_mask;
                const uint32_t s_bits_c = host_popcount_u64(s_m);
                if (s_bits_c == 0U) return;
                const uint64_t c_strip_len = 1ULL << host_popcount_u64(c.bit_dep_mask & low_sb_mask);
                bool cached = false;
                if (!c.is_gpu_eq_point) {
                    if (c.is_fp) {
                        cached = (ctx.lookup_cached_dev_ptr(c.fp_data.data(), c.fp_data.size()) != nullptr);
                    } else {
                        cached = (ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) != nullptr);
                    }
                }
                if (!c.is_gpu_eq_point && !cached) {
                    strip_bytes += c_strip_len * (c.is_fp ? sizeof(Fp) : sizeof(ExtField));
                }
                if (S >= 2U && host_ctz_u64(s_m) + 1U < S) {
                    strip_bytes += (c_strip_len >> 1) * sizeof(ExtField);
                }
            };
            for (const auto& c : priv) acc_strip(c);
            for (const auto& c : pub) acc_strip(c);
            if (strip_bytes <= (1024ULL << 20)) break;
            --sb;
        }
        return sb;
    }

    static void build_col_eq_weights(uint64_t col_mask,
                                     uint32_t upto_r,
                                     const std::array<ExtField, CudaZeroCheckSession::kMaxStreamRounds>& gammas,
                                     ExtField* out64) noexcept {
        out64[0] = ExtField::one();
        size_t len = 1ULL;
        const ExtField one = ExtField::one();
        for (uint32_t j = 0U; j < upto_r; ++j) {
            if (((col_mask >> j) & 1ULL) == 0ULL) continue;
            const ExtField g = gammas[j];
            const ExtField om = one - g;
            for (size_t i = len; i > 0ULL; --i) {
                const ExtField v = out64[i - 1ULL];
                out64[i - 1ULL] = v * om;
                out64[len + (i - 1ULL)] = v * g;
            }
            len <<= 1U;
        }
    }

    void upload_all_col_fold_weights(uint32_t upto_r, IopGpuContext& ctx) {
        const size_t total_cols = priv_cols.size() + pub_cols.size();
        if (total_cols == 0ULL || upto_r == 0U) return;
        std::vector<ExtField> h_all(total_cols * 64ULL, ExtField::zero());
        for (size_t c = 0; c < priv_cols.size(); ++c) {
            if ((priv_cols[c].mask & ((1ULL << upto_r) - 1ULL)) != 0ULL) {
                build_col_eq_weights(priv_cols[c].mask, upto_r, saved_gammas, h_all.data() + c * 64ULL);
            }
        }
        for (size_t c = 0; c < pub_cols.size(); ++c) {
            if ((pub_cols[c].mask & ((1ULL << upto_r) - 1ULL)) != 0ULL) {
                build_col_eq_weights(pub_cols[c].mask, upto_r, saved_gammas,
                                     h_all.data() + (priv_cols.size() + c) * 64ULL);
            }
        }
        ctx.upload_host_to_dev(d_col_fold_w, h_all.data(), h_all.size() * sizeof(ExtField), false);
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
        const uint32_t n_priv = static_cast<uint32_t>(priv_cols.size());
        const uint32_t n_pub = static_cast<uint32_t>(pub_cols.size());

        // Streamed multi-round path for r < stream_rounds (0 GiB full-domain GPU allocs!)
        if (stream_rounds > 0U && r < stream_rounds) {
            const uint32_t sb = strip_bits;
            const uint64_t sb_low_mask = (sb >= 64U) ? ~0ULL : ((1ULL << sb) - 1ULL);
            const uint64_t r_low_mask = (r > 0U) ? ((1ULL << r) - 1ULL) : 0ULL;
            const size_t num_strips = size_t(1) << (ell - sb);
            const size_t strip_pairs = size_t(1) << (sb - 1U - r);
            const size_t eq_hi_stride = is_eq_mode ? (strip_pairs >> log2_n_lo) : 0ULL;
            if (is_eq_mode) {
                ARCHZKP_CHECK(strip_pairs >= (size_t(1) << log2_n_lo));
            }

            if (r >= 1U) {
                upload_all_col_fold_weights(r, ctx);
            }
            for (auto& col : priv_cols) col.last_hi_idx = UINT64_MAX;
            for (auto& col : pub_cols) col.last_hi_idx = UINT64_MAX;

            bool all_cur_fp = (prog_is_pure_fp || prog_is_horner_fp);
            for (const auto& col : priv_cols) {
                if (!col.is_fp || (col.mask & r_low_mask) != 0ULL) all_cur_fp = false;
            }
            for (const auto& col : pub_cols) {
                if (!col.is_fp || (col.mask & r_low_mask) != 0ULL) all_cur_fp = false;
            }

            check_cuda(cudaMemsetAsync(ctx.d_acc4, 0, 4ULL * sizeof(ExtField), ctx.stream), "memset zc d_acc4");

            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));

            auto prep_strip_cols = [&](std::vector<DevCol>& cols,
                                       size_t col_w_base,
                                       std::vector<GpuZcColMeta>& h_meta,
                                       GpuZcColMeta* d_meta,
                                       size_t hi) {
                if (cols.empty()) return;
                for (size_t c = 0; c < cols.size(); ++c) {
                    auto& col = cols[c];
                    const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                    const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                    const uint32_t r_bits = host_popcount_u64(col.mask & r_low_mask);
                    const bool changed = (c_hi_idx != col.last_hi_idx);
                    const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;

                    const Fp* raw_fp = nullptr;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        if (changed) {
                            if (col.is_fp) {
                                ctx.upload_host_to_dev(
                                    col.d_strip_raw_fp, col.host_fp_ptr + raw_off, col.strip_len * sizeof(Fp), false);
                            } else {
                                ctx.upload_host_to_dev(
                                    col.d_strip_raw_ext, col.host_ext_ptr + raw_off,
                                    col.strip_len * sizeof(ExtField), false);
                            }
                        }
                        raw_fp = col.is_fp ? col.d_strip_raw_fp : nullptr;
                        raw_ext = col.is_fp ? nullptr : col.d_strip_raw_ext;
                    } else {
                        raw_fp = col.is_fp ? (col.init_fp_ptr + raw_off) : nullptr;
                        raw_ext = col.is_fp ? nullptr : (col.init_ext_ptr + raw_off);
                    }

                    const uint64_t m_cur_strip = (col.mask & sb_low_mask) >> r;
                    h_meta[c].desc = make_bit_run_desc(m_cur_strip >> 1U, sb - 1U - r);
                    h_meta[c].has_lsb = ((m_cur_strip & 1ULL) != 0ULL) ? 1U : 0U;

                    if (r_bits == 0U) {
                        h_meta[c].is_fp = col.is_fp ? 1U : 0U;
                        h_meta[c].fp_ptr = raw_fp;
                        h_meta[c].ext_ptr = raw_ext;
                    } else {
                        if (changed) {
                            const size_t out_len = col.strip_len >> r_bits;
                            const unsigned fblocks = static_cast<unsigned>(
                                std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                            const ExtField* d_w = d_col_fold_w + (col_w_base + c) * 64ULL;
                            if (col.is_fp) {
                                zc_fold_multi_fp_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                    raw_fp, out_len, r_bits, d_w, col.d_strip_fold);
                                check_cuda(cudaGetLastError(), "zc_fold_multi_fp_kernel");
                            } else {
                                zc_fold_multi_ext_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                    raw_ext, out_len, r_bits, d_w, col.d_strip_fold);
                                check_cuda(cudaGetLastError(), "zc_fold_multi_ext_kernel");
                            }
                        }
                        h_meta[c].is_fp = 0U;
                        h_meta[c].fp_ptr = nullptr;
                        h_meta[c].ext_ptr = col.d_strip_fold;
                    }
                    col.last_hi_idx = c_hi_idx;
                }
                ctx.upload_host_to_dev(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta), false);
            };

            for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                prep_strip_cols(priv_cols, 0ULL, h_priv_meta, d_priv_meta, hi);
                prep_strip_cols(pub_cols, priv_cols.size(), h_pub_meta, d_pub_meta, hi);
                const ExtField* d_ehi_strip = is_eq_mode ? (d_ehi + hi * eq_hi_stride) : nullptr;

                if (all_cur_fp && prog_is_pure_fp) {
                    if (is_eq_mode) {
                        zc_rpn_eval_fp_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            degree, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            degree, nullptr, nullptr, 0ULL, 0U, strip_pairs, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_kernel stream");
                } else if (all_cur_fp && prog_is_horner_fp) {
                    if (is_eq_mode) {
                        zc_rpn_eval_fp_horner_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, degree, d_elo, d_ehi_strip,
                            lo_mask, log2_n_lo, strip_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_horner_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, degree, nullptr, nullptr,
                            0ULL, 0U, strip_pairs, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_horner_kernel stream");
                } else {
                    if (is_eq_mode) {
                        zc_rpn_eval_ext_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                            degree, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_ext_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                            degree, nullptr, nullptr, 0ULL, 0U, strip_pairs, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "zc_rpn_eval_ext_kernel stream");
                }

                zc_accum_block_sums_ext_k4_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc4);
                check_cuda(cudaGetLastError(), "zc_accum_block_sums_ext_k4_kernel");
            }

            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc4, 4ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc stream acc4");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc stream eval_round");

            evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            for (uint32_t k = 0U; k <= degree; ++k) {
                evals_out[k] = ctx.h_scalar_out[k];
            }
            return;
        }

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

uint64_t CudaZeroCheckSession::estimate_vram_bytes_for_stream_rounds(
    uint32_t ell,
    std::span<const GpuZeroCheckColInput> priv_cols,
    std::span<const GpuZeroCheckColInput> pub_cols,
    uint32_t stream_rounds) noexcept {
    if (ell == 0U || ell > 37U) return ~0ULL;
    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    if (stream_rounds > max_s) return ~0ULL;

    const auto& ctx = iop_ctx();
    const uint32_t sb = Impl::choose_strip_bits(ell, stream_rounds, priv_cols, pub_cols, false, ctx);
    const uint64_t low_s_mask = (stream_rounds > 0U) ? ((1ULL << stream_rounds) - 1ULL) : 0ULL;
    const uint64_t low_sb_mask = (sb >= 64U) ? ~0ULL : ((1ULL << sb) - 1ULL);

    uint64_t total = (ell >= 28U) ? (512ULL << 20) : (256ULL << 20);
    if (stream_rounds > 0U) {
        total += (priv_cols.size() + pub_cols.size()) * 64ULL * sizeof(ExtField) + 4096ULL;
    }

    auto acc_col = [&](const GpuZeroCheckColInput& c) {
        const uint64_t sz = 1ULL << host_popcount_u64(c.bit_dep_mask);
        const uint64_t s_m = c.bit_dep_mask & low_s_mask;
        const uint32_t s_bits = host_popcount_u64(s_m);
        bool cached = false;
        if (!c.is_gpu_eq_point) {
            if (c.is_fp) {
                cached = (ctx.lookup_cached_dev_ptr(c.fp_data.data(), c.fp_data.size()) != nullptr);
            } else {
                cached = (ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) != nullptr);
            }
        }
        const bool streamed_host = (stream_rounds > 0U && s_bits > 0U && !c.is_gpu_eq_point && !cached);

        if (c.is_gpu_eq_point) {
            total += 24ULL * sz;
        } else if (!cached && !streamed_host) {
            total += (c.is_fp ? 8ULL : 24ULL) * sz;
        }

        if (s_bits > 0U) {
            const uint64_t after_s = sz >> s_bits;
            total += 24ULL * after_s;
            if (after_s >= 2ULL) total += 24ULL * (after_s >> 1);
        } else {
            if (sz >= 2ULL) total += 24ULL * (sz >> 1);
            if (sz >= 4ULL) total += 24ULL * (sz >> 2);
        }

        if (stream_rounds > 0U && s_bits > 0U) {
            const uint64_t c_strip_len = 1ULL << host_popcount_u64(c.bit_dep_mask & low_sb_mask);
            if (streamed_host) {
                total += c_strip_len * (c.is_fp ? 8ULL : 24ULL);
            }
            if (stream_rounds >= 2U && host_ctz_u64(s_m) + 1U < stream_rounds) {
                total += (c_strip_len >> 1) * 24ULL;
            }
        }
        total += 2048ULL;
    };
    for (const auto& c : priv_cols) acc_col(c);
    for (const auto& c : pub_cols) acc_col(c);

    if (ell > 0U && ell <= 37U) {
        const uint32_t rem0 = ell - 1U;
        const uint32_t m_hi = rem0 - (rem0 / 2U);
        total += 48ULL * (1ULL << m_hi);
    }
    return total;
}

uint64_t CudaZeroCheckSession::estimate_vram_bytes(uint32_t ell,
                                                   std::span<const GpuZeroCheckColInput> priv_cols,
                                                   std::span<const GpuZeroCheckColInput> pub_cols) noexcept {
    return estimate_vram_bytes_for_stream_rounds(ell, priv_cols, pub_cols, 0U);
}

uint32_t CudaZeroCheckSession::select_stream_rounds(uint32_t ell,
                                                    std::span<const GpuZeroCheckColInput> priv_cols,
                                                    std::span<const GpuZeroCheckColInput> pub_cols,
                                                    uint64_t avail_vram_bytes) noexcept {
    if (ell == 0U || ell > 37U) return UINT32_MAX;
    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    for (uint32_t s = 0U; s <= max_s; ++s) {
        if (estimate_vram_bytes_for_stream_rounds(ell, priv_cols, pub_cols, s) <= avail_vram_bytes) {
            return s;
        }
    }
    return UINT32_MAX;
}

CudaZeroCheckSession::CudaZeroCheckSession(uint32_t ell,
                                           uint32_t degree,
                                           bool is_eq_mode,
                                           std::span<const GpuZeroCheckColInput> priv_cols,
                                           std::span<const GpuZeroCheckColInput> pub_cols,
                                           std::span<const GpuPolyInst> prog,
                                           std::span<const ExtField> tau,
                                           uint32_t forced_stream_rounds)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(ell >= 1U && ell <= 37U && degree >= 1U && degree <= 3U);
    ARCHZKP_CHECK(priv_cols.size() <= kMaxPrivCols && pub_cols.size() <= kMaxPubCols);
    ARCHZKP_CHECK(!prog.empty() && prog.size() <= kMaxProgLen);

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    uint32_t eff_s = 0U;
    bool force_small_strips = false;
    if (forced_stream_rounds == UINT32_MAX) {
        const uint32_t auto_s = select_stream_rounds(ell, priv_cols, pub_cols, cuda_iop_effective_free_vram_bytes());
        ARCHZKP_CHECK(auto_s != UINT32_MAX);
        eff_s = auto_s;
    } else {
        eff_s = std::min(forced_stream_rounds, max_s);
        force_small_strips = (eff_s > 0U);
    }

    impl_->ell = ell;
    impl_->degree = degree;
    impl_->stream_rounds = eff_s;
    impl_->strip_bits = Impl::choose_strip_bits(ell, eff_s, priv_cols, pub_cols, force_small_strips, ctx);
    impl_->is_eq_mode = is_eq_mode;
    impl_->prog_len = static_cast<uint32_t>(prog.size());

    std::vector<GpuPolyInstFp> h_fp_prog;
    std::vector<ExtField> h_horner_weights;
    compile_fp_rpn_variants(prog, impl_->prog_is_pure_fp, impl_->prog_is_horner_fp, h_fp_prog, h_horner_weights);
    impl_->fp_prog_len = static_cast<uint32_t>(h_fp_prog.size());
    impl_->num_horner_weights = static_cast<uint32_t>(h_horner_weights.size());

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
    const size_t off_col_fold_w =
        (eff_s > 0U && (!priv_cols.empty() || !pub_cols.empty()))
            ? reserve((priv_cols.size() + pub_cols.size()) * 64ULL * sizeof(ExtField))
            : 0ULL;

    const uint64_t low_s_mask = (eff_s > 0U) ? ((1ULL << eff_s) - 1ULL) : 0ULL;
    const uint64_t low_sb_mask = (impl_->strip_bits >= 64U) ? ~0ULL : ((1ULL << impl_->strip_bits) - 1ULL);

    struct ColPlan {
        bool is_cached = false;
        bool is_gpu_eq = false;
        bool is_streamed_host = false;
        uint32_t s_bits = 0U;
        uint32_t first_s_bit = 64U;
        size_t strip_len = 0ULL;
        size_t off_init = 0;
        size_t off_pt = 0;
        size_t off_strip_raw = 0;
        size_t off_strip_fold = 0;
        size_t off_buf_a = 0;
        size_t off_buf_b = 0;
        bool has_strip_fold = false;
        bool has_buf_a = false;
        bool has_buf_b = false;
        const Fp* cached_fp = nullptr;
        const ExtField* cached_ext = nullptr;
        size_t expected = 0;
    };
    auto plan_cols = [&](std::span<const GpuZeroCheckColInput> src, std::vector<ColPlan>& out_plans) {
        out_plans.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& cp = out_plans[c];
            cp.expected = size_t(1) << host_popcount_u64(src[c].bit_dep_mask);
            const uint64_t s_m = src[c].bit_dep_mask & low_s_mask;
            cp.s_bits = host_popcount_u64(s_m);
            cp.first_s_bit = (cp.s_bits > 0U) ? host_ctz_u64(s_m) : 64U;
            cp.strip_len = (eff_s > 0U) ? (size_t(1) << host_popcount_u64(src[c].bit_dep_mask & low_sb_mask)) : cp.expected;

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
                } else if (eff_s > 0U && cp.s_bits > 0U) {
                    cp.is_streamed_host = true;
                    cp.off_strip_raw = reserve(cp.strip_len * sizeof(Fp));
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(Fp));
                }
            } else {
                ARCHZKP_CHECK(src[c].ext_data.size() == cp.expected);
                cp.cached_ext = ctx.lookup_cached_dev_ptr(src[c].ext_data.data(), cp.expected);
                if (cp.cached_ext != nullptr) {
                    cp.is_cached = true;
                } else if (eff_s > 0U && cp.s_bits > 0U) {
                    cp.is_streamed_host = true;
                    cp.off_strip_raw = reserve(cp.strip_len * sizeof(ExtField));
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(ExtField));
                }
            }

            if (eff_s >= 2U && cp.s_bits > 0U && cp.first_s_bit + 1U < eff_s) {
                cp.has_strip_fold = true;
                cp.off_strip_fold = reserve((cp.strip_len >> 1) * sizeof(ExtField));
            }

            if (cp.s_bits > 0U) {
                const size_t after_s = cp.expected >> cp.s_bits;
                cp.has_buf_a = true;
                cp.off_buf_a = reserve(after_s * sizeof(ExtField));
                if (after_s >= 2ULL) {
                    cp.has_buf_b = true;
                    cp.off_buf_b = reserve((after_s >> 1) * sizeof(ExtField));
                }
            } else {
                if (cp.expected >= 2ULL) {
                    cp.has_buf_a = true;
                    cp.off_buf_a = reserve((cp.expected >> 1) * sizeof(ExtField));
                }
                if (cp.expected >= 4ULL) {
                    cp.has_buf_b = true;
                    cp.off_buf_b = reserve((cp.expected >> 2) * sizeof(ExtField));
                }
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
    impl_->d_col_fold_w =
        (eff_s > 0U && (!priv_cols.empty() || !pub_cols.empty()))
            ? reinterpret_cast<ExtField*>(base + off_col_fold_w)
            : nullptr;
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
            dc.strip_len = cp.strip_len;
            dc.s_bits = cp.s_bits;
            dc.first_s_bit = cp.first_s_bit;
            dc.is_streamed_host = cp.is_streamed_host;
            dc.cur_bank = 0U;
            dc.buf_a = cp.has_buf_a ? reinterpret_cast<ExtField*>(base + cp.off_buf_a) : nullptr;
            dc.buf_b = cp.has_buf_b ? reinterpret_cast<ExtField*>(base + cp.off_buf_b) : nullptr;
            dc.d_strip_fold = cp.has_strip_fold ? reinterpret_cast<ExtField*>(base + cp.off_strip_fold) : nullptr;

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
                dc.host_fp_ptr = src[c].fp_data.data();
                if (cp.is_cached) {
                    dc.init_fp_ptr = cp.cached_fp;
                } else if (cp.is_streamed_host) {
                    dc.d_strip_raw_fp = reinterpret_cast<Fp*>(base + cp.off_strip_raw);
                } else {
                    auto* dst_fp = reinterpret_cast<Fp*>(base + cp.off_init);
                    dc.init_fp_ptr = dst_fp;
                    ctx.upload_host_to_dev(dst_fp, src[c].fp_data.data(), cp.expected * sizeof(Fp), false);
                }
            } else {
                dc.is_fp = false;
                dc.host_ext_ptr = src[c].ext_data.data();
                if (cp.is_cached) {
                    dc.init_ext_ptr = cp.cached_ext;
                } else if (cp.is_streamed_host) {
                    dc.d_strip_raw_ext = reinterpret_cast<ExtField*>(base + cp.off_strip_raw);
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

CudaZeroCheckSession::~CudaZeroCheckSession() = default;

uint32_t CudaZeroCheckSession::stream_rounds() const noexcept {
    return impl_->stream_rounds;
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

    if (impl_->stream_rounds > 0U && r < impl_->stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->stream_rounds) {
            return;
        }
        const uint32_t S = impl_->stream_rounds;
        const uint32_t sb = impl_->strip_bits;
        const size_t num_strips = size_t(1) << (impl_->ell - sb);
        impl_->upload_all_col_fold_weights(S, ctx);

        auto materialize_cols = [&](std::vector<Impl::DevCol>& cols, size_t col_w_base) {
            for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                for (size_t c = 0; c < cols.size(); ++c) {
                    auto& col = cols[c];
                    if (col.s_bits == 0U) continue;
                    const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                    if ((static_cast<uint64_t>(hi) & ~hi_mask) != 0ULL) continue;
                    const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                    const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;
                    const size_t out_len = col.strip_len >> col.s_bits;
                    const size_t out_off = static_cast<size_t>(c_hi_idx) * out_len;
                    ARCHZKP_CHECK(col.buf_a != nullptr && out_len >= 1ULL);

                    const Fp* raw_fp = nullptr;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        if (col.is_fp) {
                            ctx.upload_host_to_dev(
                                col.d_strip_raw_fp, col.host_fp_ptr + raw_off, col.strip_len * sizeof(Fp), false);
                            raw_fp = col.d_strip_raw_fp;
                        } else {
                            ctx.upload_host_to_dev(
                                col.d_strip_raw_ext, col.host_ext_ptr + raw_off,
                                col.strip_len * sizeof(ExtField), false);
                            raw_ext = col.d_strip_raw_ext;
                        }
                    } else {
                        raw_fp = col.is_fp ? (col.init_fp_ptr + raw_off) : nullptr;
                        raw_ext = col.is_fp ? nullptr : (col.init_ext_ptr + raw_off);
                    }

                    const unsigned blocks = static_cast<unsigned>(
                        std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                    if (col.s_bits == 1U) {
                        const ExtField g_only = impl_->saved_gammas[col.first_s_bit];
                        if (col.is_fp) {
                            lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_fp, out_len, g_only, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream lift_fold_mle_fp_kernel");
                        } else {
                            fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_ext, out_len, g_only, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_mle_ext_kernel");
                        }
                    } else {
                        const ExtField* d_w = impl_->d_col_fold_w + (col_w_base + c) * 64ULL;
                        if (col.is_fp) {
                            zc_fold_multi_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_fp, out_len, col.s_bits, d_w, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_multi_fp");
                        } else {
                            zc_fold_multi_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_ext, out_len, col.s_bits, d_w, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_multi_ext");
                        }
                    }
                }
            }
            for (auto& col : cols) {
                if (col.s_bits > 0U) {
                    col.is_fp = false;
                    col.cur_bank = 1U;
                    col.cur_len = col.init_len >> col.s_bits;
                }
            }
        };

        materialize_cols(impl_->priv_cols, 0ULL);
        materialize_cols(impl_->pub_cols, impl_->priv_cols.size());
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc stream fold_round");
        return;
    }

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
    fp_priv_vals.reserve(impl_->priv_cols.size());
    fp_pub_vals.reserve(impl_->pub_cols.size());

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
    bundle.init(src, /*allow_full_resident=*/false, cap, 0ULL, ctx);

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
// Persistent-HBM3 GPU LogUp-GKR Tree Engine (Dynamic rebuilt in [0..5]!)
// ============================================================================

struct CudaLogUpGkrTree::Impl {
    static constexpr size_t kStripCapS1 = 1ULL << 22;   // 4M elems/half when S == 1 (<= 384 MiB)
    static constexpr size_t kStripCapSGe2 = 1ULL << 21; // 2M elems/half when S >= 2 (<= 288 MiB w/ fold buf)
    static constexpr uint32_t kMaxLayerStreamRounds = 6U;

    uint32_t ell = 0U;
    uint32_t rebuilt = 0U;
    uint32_t slab_max_layer = 0U;
    uint64_t num_rows = 0ULL;
    size_t arena_bytes = 0ULL;

    DeviceLogUpSourceBundle src_bundle;

    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* arena_base = nullptr;

    // Phase A slab pointers (1-indexed binary-tree slab storing layers 0 .. slab_max_layer)
    ExtField* d_slab_p = nullptr;
    ExtField* d_slab_q = nullptr;

    // Active layer state
    uint32_t active_k = 0U;
    uint32_t active_leaf_depth = 0U;      // ell - 1 - k (0 for bottom layer, >= 1 for rebuilt layers)
    uint32_t active_stream_rounds = 1U;   // S in [1..6] for Phase B; 1 for Phase A
    size_t active_strip_elems = 0ULL;
    bool active_is_phase_b = false;
    bool active_is_unit_p = false;
    bool active_is_unit_fp = false;
    bool bottom_cached_in_strip = false;
    bool cur_in_slab_or_strip = false;
    bool has_tau = false;
    size_t cur_len = 0ULL;
    std::array<ExtField, kMaxLayerStreamRounds> saved_gammas{};

    // Phase A round-0 read pointers into d_slab
    const ExtField* slab_p0 = nullptr;
    const ExtField* slab_q0 = nullptr;
    const ExtField* slab_p1 = nullptr;
    const ExtField* slab_q1 = nullptr;

    // Active resident buffers (carved inside arena_base)
    ExtField* d_cur_p0 = nullptr;
    ExtField* d_cur_q0 = nullptr;
    ExtField* d_cur_p1 = nullptr;
    ExtField* d_cur_q1 = nullptr;
    ExtField* d_nxt_p0 = nullptr;
    ExtField* d_nxt_q0 = nullptr;
    ExtField* d_nxt_p1 = nullptr;
    ExtField* d_nxt_q1 = nullptr;

    // Phase B strip & folded-strip scratch buffers (carved inside arena_base)
    ExtField* d_strip_p0 = nullptr;
    ExtField* d_strip_q0 = nullptr;
    ExtField* d_strip_p1 = nullptr;
    ExtField* d_strip_q1 = nullptr;
    ExtField* d_strip_f_p0 = nullptr;
    ExtField* d_strip_f_q0 = nullptr;
    ExtField* d_strip_f_p1 = nullptr;
    ExtField* d_strip_f_q1 = nullptr;

    ~Impl() {
        iop_ctx().release_arena(borrowed_arena);
    }

    static uint32_t clamp_rebuilt(uint32_t ell_in, uint32_t req_rebuilt) noexcept {
        if (ell_in <= 1U) return 0U;
        const uint32_t max_r = std::min(kMaxRebuilt, ell_in - 2U);
        return std::min(req_rebuilt, max_r);
    }

    static size_t phase_b_strip_cap(uint32_t k, uint32_t leaf_depth, uint32_t S, bool any_streamed) noexcept {
        const size_t half_k = size_t(1) << k;
        size_t cap = std::min<size_t>(half_k, (S == 1U) ? kStripCapS1 : kStripCapSGe2);
        if (any_streamed) {
            const uint32_t num_stripes = 1U << (leaf_depth + 1U);
            const size_t stream_lim = std::max<size_t>(size_t(1) << S, (1ULL << 24) / num_stripes);
            cap = std::min(cap, stream_lim);
        }
        return cap;
    }

    static uint64_t phase_b_layer_bytes(uint32_t ell_in,
                                        uint32_t k,
                                        bool tree_is_unit_p,
                                        uint32_t S,
                                        bool any_streamed) noexcept {
        const uint32_t leaf_depth = ell_in - 1U - k;
        const bool layer_unit_p = (leaf_depth == 0U) && tree_is_unit_p;
        const size_t half_k = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half_k >> S);
        const size_t cap_nxt = std::max<size_t>(1, half_k >> (S + 1U));
        const size_t strip_cap = phase_b_strip_cap(k, leaf_depth, S, any_streamed);
        const size_t num_arr = layer_unit_p ? 2ULL : 4ULL;

        size_t off = 0;
        auto sim_carve = [&](size_t cnt) {
            off = align_up_256(off) + cnt * sizeof(ExtField);
        };
        for (size_t i = 0; i < num_arr; ++i) sim_carve(cap_cur);
        for (size_t i = 0; i < num_arr; ++i) sim_carve(cap_nxt);
        for (size_t i = 0; i < num_arr; ++i) sim_carve(strip_cap);
        if (S >= 2U) {
            const size_t f_cap = std::max<size_t>(1, strip_cap >> 1);
            for (size_t i = 0; i < num_arr; ++i) sim_carve(f_cap);
        }
        return align_up_256(off);
    }

    static uint32_t choose_phase_b_S(uint32_t ell_in,
                                     uint32_t k,
                                     bool tree_is_unit_p,
                                     uint64_t budget_bytes,
                                     bool any_streamed) noexcept {
        const uint32_t max_s = std::min(k, kMaxLayerStreamRounds);
        for (uint32_t s = 1U; s <= max_s; ++s) {
            if (phase_b_layer_bytes(ell_in, k, tree_is_unit_p, s, any_streamed) <= budget_bytes) {
                return s;
            }
        }
        return std::max(1U, max_s);
    }

    static uint64_t compute_arena_bytes(uint32_t ell_in, bool tree_is_unit_p, uint32_t req_rebuilt) noexcept {
        const uint32_t rb = clamp_rebuilt(ell_in, req_rebuilt);
        const uint32_t top_layer = ell_in - 1U - rb;
        const uint64_t slab_n = 1ULL << (top_layer + 1U);
        const uint64_t slab_bytes = align_up_256(align_up_256(slab_n * sizeof(ExtField)) + slab_n * sizeof(ExtField));
        uint64_t need = slab_bytes;
        for (uint32_t k = top_layer; k < ell_in; ++k) {
            const uint32_t s = choose_phase_b_S(ell_in, k, tree_is_unit_p, slab_bytes, /*any_streamed=*/false);
            const uint64_t lb = phase_b_layer_bytes(ell_in, k, tree_is_unit_p, s, /*any_streamed=*/false);
            if (lb > need) need = lb;
        }
        return align_up_256(need + 4096ULL);
    }

    void setup_phase_a_slab_ptrs() noexcept {
        const size_t slab_n = size_t(1) << (slab_max_layer + 1U);
        size_t off = 0;
        auto carve = [&](size_t count) -> ExtField* {
            const size_t cur = align_up_256(off);
            off = cur + count * sizeof(ExtField);
            return reinterpret_cast<ExtField*>(arena_base + cur);
        };
        d_slab_p = carve(slab_n);
        d_slab_q = carve(slab_n);
        d_cur_p0 = d_cur_q0 = d_cur_p1 = d_cur_q1 = nullptr;
        d_nxt_p0 = d_nxt_q0 = d_nxt_p1 = d_nxt_q1 = nullptr;
        d_strip_p0 = d_strip_q0 = d_strip_p1 = d_strip_q1 = nullptr;
        d_strip_f_p0 = d_strip_f_q0 = d_strip_f_p1 = d_strip_f_q1 = nullptr;
    }

    // At Phase-A layer k (1 <= k < slab_max_layer), live children live in [2*half .. slab_n),
    // while [0 .. 2*half) holds already-proved layers [0 .. k]. Aliasing d_cur into d_slab_p[0..2*half)
    // and d_nxt into d_slab_q[0..2*half) is 100% disjoint -> 0 extra Phase-A VRAM!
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

    void setup_phase_b_layer_ptrs(uint32_t k) {
        const uint32_t leaf_depth = ell - 1U - k;
        const uint32_t S = choose_phase_b_S(ell, k, src_bundle.is_unit_p, arena_bytes, src_bundle.any_streamed);
        const size_t half_k = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half_k >> S);
        const size_t cap_nxt = std::max<size_t>(1, half_k >> (S + 1U));
        const size_t strip_cap = phase_b_strip_cap(k, leaf_depth, S, src_bundle.any_streamed);

        active_leaf_depth = leaf_depth;
        active_stream_rounds = S;
        active_strip_elems = strip_cap;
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
            d_strip_p0 = d_strip_p1 = d_strip_f_p0 = d_strip_f_p1 = nullptr;
            d_cur_q0 = carve(cap_cur);
            d_cur_q1 = carve(cap_cur);
            d_nxt_q0 = carve(cap_nxt);
            d_nxt_q1 = carve(cap_nxt);
            if (!active_is_unit_fp || S >= 2U) {
                d_strip_q0 = carve(strip_cap);
                d_strip_q1 = carve(strip_cap);
            } else {
                d_strip_q0 = d_strip_q1 = nullptr;
            }
            if (S >= 2U) {
                const size_t f_cap = std::max<size_t>(1, strip_cap >> 1);
                d_strip_f_q0 = carve(f_cap);
                d_strip_f_q1 = carve(f_cap);
            } else {
                d_strip_f_q0 = d_strip_f_q1 = nullptr;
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
            d_strip_p0 = carve(strip_cap);
            d_strip_q0 = carve(strip_cap);
            d_strip_p1 = carve(strip_cap);
            d_strip_q1 = carve(strip_cap);
            if (S >= 2U) {
                const size_t f_cap = std::max<size_t>(1, strip_cap >> 1);
                d_strip_f_p0 = carve(f_cap);
                d_strip_f_q0 = carve(f_cap);
                d_strip_f_p1 = carve(f_cap);
                d_strip_f_q1 = carve(f_cap);
            } else {
                d_strip_f_p0 = d_strip_f_q0 = d_strip_f_p1 = d_strip_f_q1 = nullptr;
            }
        }
        ARCHZKP_CHECK(off <= arena_bytes);
    }

    void materialize_phase_b_strip(uint64_t elem_off, size_t elem_take, IopGpuContext& ctx) {
        if (active_leaf_depth == 0U) {
            if (active_is_unit_p) {
                src_bundle.launch_leaf_strip_q_only_materialize(elem_off, elem_take, d_strip_q0, d_strip_q1, ctx);
            } else {
                src_bundle.launch_leaf_strip_materialize(
                    elem_off, elem_take, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
            }
        } else {
            src_bundle.launch_layer_strip_materialize(
                active_k, active_leaf_depth, elem_off, elem_take, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
        }
    }

    void eval_ptrs(const ExtField* p0_ptr,
                   const ExtField* q0_ptr,
                   const ExtField* p1_ptr,
                   const ExtField* q1_ptr,
                   const ExtField* d_elo,
                   const ExtField* d_ehi,
                   size_t lo_mask,
                   uint32_t log2_n_lo,
                   size_t half,
                   ExtField lambda_k,
                   std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));

        if (active_is_unit_p) {
            logup_gkr_round_evals_unit_p_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                q0_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_kernel");
        }

        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "gkr_tree reduce3");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr_tree out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree eval");
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }

    // Unified evaluator shared by BOTH eval_layer_round and eval_layer_round_gpu_eq!
    void eval_layer_round_impl(uint32_t r,
                               const ExtField* d_elo,
                               const ExtField* d_ehi,
                               size_t n_lo,
                               size_t n_hi,
                               ExtField lambda_k,
                               std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const uint32_t log2_n_lo = log2_exact_u64(n_lo);
        const size_t lo_mask = n_lo - 1ULL;
        const size_t half = n_lo * n_hi;

        // Fast path 1: Fused bottom-layer Round 0 directly from Fp (ZERO strip allocs/writes!)
        if (r == 0U && active_is_phase_b && active_leaf_depth == 0U && active_is_unit_fp) {
            const ExtField c0 = src_bundle.two_gamma + lambda_k * src_bundle.gamma2;
            ExtField c1 = lambda_k * src_bundle.gamma;
            c1.c0 += Fp::one();
            const ExtField c2 = lambda_k;
            const uint64_t half_elems = num_rows >> 1;

            if (!src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, cur_len, ctx);
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, half, d_elo, d_ehi, lo_mask, log2_n_lo, c0, c1, c2, ctx.d_bout);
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

            const size_t strip_pairs_cap = active_strip_elems >> 1;
            ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
            const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
            evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
            for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
                const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
                const size_t strip_pairs = hi_take * n_lo;
                const size_t elem_take = 2ULL * strip_pairs;
                const uint64_t elem_off = 2ULL * hi_off * n_lo;
                const GpuLogUpColDev dev0 =
                    src_bundle.val_holders[0].prepare_strip(half_elems, elem_off, elem_take, ctx);
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, elem_off, strip_pairs, d_elo, d_ehi + hi_off,
                    lo_mask, log2_n_lo, c0, c1, c2, ctx.d_bout);
                check_cuda(cudaGetLastError(), "gkr stream bottom_r0_eval_unit_fp");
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

        // Fast path 2: Streamed Phase-B rounds r in [0 .. active_stream_rounds - 1]
        if (active_is_phase_b && r < active_stream_rounds && !bottom_cached_in_strip) {
            const size_t strip_pairs_cap = active_strip_elems >> (r + 1U);
            ARCHZKP_CHECK(strip_pairs_cap >= 1ULL && n_lo <= strip_pairs_cap);
            const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
            if (r >= 1U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
            }

            evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
            for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
                const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
                const size_t strip_pairs = hi_take * n_lo;
                const size_t strip_cur = 2ULL * strip_pairs;
                const size_t elem_take = strip_cur << r;
                const uint64_t elem_off = (2ULL * hi_off * n_lo) << r;

                materialize_phase_b_strip(elem_off, elem_take, ctx);

                std::array<ExtField, 3> part{};
                if (r == 0U) {
                    eval_ptrs(d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1,
                              d_elo, d_ehi + hi_off, lo_mask, log2_n_lo, strip_pairs, lambda_k, part);
                } else {
                    const unsigned fblocks = static_cast<unsigned>(
                        std::min<size_t>((strip_cur + 255ULL) / 256ULL, 65535ULL));
                    if (active_is_unit_p) {
                        logup_gkr_fold_multi2_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                            d_strip_q0, d_strip_q1, strip_cur, r, ctx.d_fold_w, d_strip_f_q0, d_strip_f_q1);
                        check_cuda(cudaGetLastError(), "gkr_tree eval fold_multi2");
                    } else {
                        logup_gkr_fold_multi4_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                            d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, strip_cur, r, ctx.d_fold_w,
                            d_strip_f_p0, d_strip_f_q0, d_strip_f_p1, d_strip_f_q1);
                        check_cuda(cudaGetLastError(), "gkr_tree eval fold_multi4");
                    }
                    eval_ptrs(d_strip_f_p0, d_strip_f_q0, d_strip_f_p1, d_strip_f_q1,
                              d_elo, d_ehi + hi_off, lo_mask, log2_n_lo, strip_pairs, lambda_k, part);
                }
                evals_out[0] += part[0];
                evals_out[1] += part[1];
                evals_out[2] += part[2];
            }
            return;
        }

        // Resident Phase-A (r == 0 in slab, r >= 1 in d_cur) or cached-strip Phase-B (r == 0 in d_strip, r >= S in d_cur)
        const bool use_r0_src = (r == 0U);
        const ExtField* p0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p0 : slab_p0) : d_cur_p0;
        const ExtField* q0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q0 : slab_q0) : d_cur_q0;
        const ExtField* p1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p1 : slab_p1) : d_cur_p1;
        const ExtField* q1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q1 : slab_q1) : d_cur_q1;
        eval_ptrs(p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, evals_out);
    }
};

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(uint32_t ell, bool is_unit_p, uint32_t rebuilt) noexcept {
    if (ell == 0U || ell > 40U) return ~0ULL;
    const uint64_t arena = Impl::compute_arena_bytes(ell, is_unit_p, rebuilt);
    return arena + (768ULL << 20);  // 768 MiB safety headroom
}

uint32_t CudaLogUpGkrTree::select_rebuilt(uint32_t ell, bool is_unit_p, uint64_t avail_vram_bytes) noexcept {
    if (ell == 0U || ell > 40U) return UINT32_MAX;
    const uint32_t max_r = (ell >= 2U) ? std::min(kMaxRebuilt, ell - 2U) : 0U;
    for (uint32_t rb = 0U; rb <= max_r; ++rb) {
        if (estimate_vram_bytes(ell, is_unit_p, rb) <= avail_vram_bytes) {
            return rb;
        }
    }
    return UINT32_MAX;
}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                                   std::string_view stmt_id,
                                   uint32_t rebuilt)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    impl_->num_rows = src.num_rows;
    impl_->ell = log2_exact_u64(src.num_rows);
    impl_->rebuilt = Impl::clamp_rebuilt(impl_->ell, rebuilt);
    impl_->slab_max_layer = impl_->ell - 1U - impl_->rebuilt;

    const bool tree_is_unit_p = (src.p_is_const_one && !src.negate_p);
    const size_t arena_bytes = static_cast<size_t>(Impl::compute_arena_bytes(impl_->ell, tree_is_unit_p, impl_->rebuilt));
    impl_->arena_bytes = arena_bytes;

    // Acquire the tree arena BEFORE initializing src_bundle so uncached-source residency checks
    // measure true remaining VRAM after the arena is reserved.
    impl_->arena_base = ctx.acquire_arena(arena_bytes, impl_->owned_arena, impl_->borrowed_arena);
    impl_->setup_phase_a_slab_ptrs();

    const uint32_t reduce_depth = impl_->rebuilt + 1U;
    const uint64_t top_len = src.num_rows >> reduce_depth;
    const size_t init_strip_cap = static_cast<size_t>(std::min<uint64_t>(src.num_rows >> 1, Impl::kStripCapS1));
    impl_->src_bundle.init(src, /*allow_full_resident=*/true, init_strip_cap, /*reserved_tree_vram=*/0ULL, ctx);

    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset gkr_tree d_pole");

    // Fill layer `slab_max_layer` directly at offset `top_len` (reduces 2^(rebuilt+1) leaves/thread!).
    if (!impl_->src_bundle.any_streamed) {
        impl_->src_bundle.launch_leaf_reduce_depth_strip(
            reduce_depth, 0ULL, static_cast<size_t>(top_len),
            impl_->d_slab_p + top_len, impl_->d_slab_q + top_len, ctx.d_pole, ctx);
    } else {
        const uint32_t num_stripes = 1U << reduce_depth;
        const size_t build_strip = static_cast<size_t>(
            std::min<uint64_t>(top_len, std::max<size_t>(1024ULL, (1ULL << 24) / num_stripes)));
        for (uint64_t off = 0ULL; off < top_len; off += build_strip) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(build_strip, top_len - off));
            impl_->src_bundle.launch_leaf_reduce_depth_strip(
                reduce_depth, off, take,
                impl_->d_slab_p + top_len + off, impl_->d_slab_q + top_len + off, ctx.d_pole, ctx);
        }
    }

    // Build layers slab_max_layer - 1 down to 0 strictly in HBM3e before single pole check sync!
    for (int k = static_cast<int>(impl_->slab_max_layer) - 1; k >= 0; --k) {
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
        impl_.reset();
        throw LogUpPoleAbortError("LogUp-GKR denominator pole detected on GPU in " + std::string(stmt_id));
    }
}

CudaLogUpGkrTree::~CudaLogUpGkrTree() = default;

uint32_t CudaLogUpGkrTree::ell() const noexcept {
    return impl_->ell;
}

uint32_t CudaLogUpGkrTree::rebuilt() const noexcept {
    return impl_->rebuilt;
}

uint32_t CudaLogUpGkrTree::slab_max_layer() const noexcept {
    return impl_->slab_max_layer;
}

uint32_t CudaLogUpGkrTree::active_stream_rounds() const noexcept {
    return impl_->active_stream_rounds;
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
    ARCHZKP_CHECK(layer_idx <= impl_->slab_max_layer);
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

    if (k + 1U <= impl_->slab_max_layer) {
        impl_->setup_phase_a_layer_ptrs(k);
        impl_->active_is_phase_b = false;
        impl_->active_leaf_depth = 0U;
        impl_->active_stream_rounds = 1U;
        impl_->active_strip_elems = 0ULL;
        impl_->active_is_unit_p = false;
        impl_->active_is_unit_fp = false;
        impl_->bottom_cached_in_strip = false;
        const size_t base = size_t(1) << (k + 1U);
        impl_->slab_p0 = impl_->d_slab_p + base;
        impl_->slab_q0 = impl_->d_slab_q + base;
        impl_->slab_p1 = impl_->d_slab_p + base + half;
        impl_->slab_q1 = impl_->d_slab_q + base + half;
    } else {
        impl_->active_is_phase_b = true;
        const bool is_bottom = (k + 1U == impl_->ell);
        impl_->active_is_unit_p = is_bottom && impl_->src_bundle.is_unit_p;
        impl_->active_is_unit_fp = is_bottom && impl_->src_bundle.is_unit_fp_fast;
        impl_->setup_phase_b_layer_ptrs(k);

        if (impl_->active_stream_rounds == 1U &&
            !(is_bottom && impl_->active_is_unit_fp) &&
            half <= impl_->active_strip_elems) {
            impl_->bottom_cached_in_strip = true;
            impl_->materialize_phase_b_strip(0ULL, half, ctx);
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
    const size_t half = impl_->cur_len >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi) && n_lo * n_hi == half);

    ctx.ensure_eq_bufs(n_lo, n_hi);
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), n_hi * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_hi");

    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, evals_out);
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

    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(ctx.d_tau + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);

    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, evals_out);
}

void CudaLogUpGkrTree::fold_layer_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->active_k);
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);

    // Phase-B streamed rounds r < active_stream_rounds
    if (impl_->active_is_phase_b && r < impl_->active_stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->active_stream_rounds) {
            impl_->cur_len = nh;
            return;
        }
        const uint32_t S = impl_->active_stream_rounds;
        // Final streamed round r == S - 1: materialize d_cur_* of length nh = half_k >> S!
        if (S == 1U && impl_->active_leaf_depth == 0U && impl_->active_is_unit_fp) {
            const uint64_t half_elems = impl_->num_rows >> 1;
            if (!impl_->src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, nh, impl_->src_bundle.gamma, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_fold_unit_fp_kernel");
            } else {
                const size_t pair_cap = impl_->active_strip_elems >> 1;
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

        if (S == 1U && impl_->bottom_cached_in_strip) {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (impl_->active_is_unit_p) {
                logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    impl_->d_strip_q0, impl_->d_strip_q1, nh, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "gkr_tree cached r0 fold2");
            } else {
                logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                    nh, gamma_r, impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "gkr_tree cached r0 fold4");
            }
            impl_->cur_len = nh;
            impl_->cur_in_slab_or_strip = false;
            return;
        }

        if (S >= 2U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
        }
        const size_t out_cap = std::max<size_t>(1ULL, impl_->active_strip_elems >> S);
        for (size_t out_off = 0; out_off < nh; out_off += out_cap) {
            const size_t out_take = std::min(out_cap, nh - out_off);
            const size_t elem_take = out_take << S;
            const uint64_t elem_off = static_cast<uint64_t>(out_off) << S;
            impl_->materialize_phase_b_strip(elem_off, elem_take, ctx);

            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((out_take + 255ULL) / 256ULL, 65535ULL));
            if (S == 1U) {
                if (impl_->active_is_unit_p) {
                    logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_q0, impl_->d_strip_q1, out_take, gamma_r,
                        impl_->d_cur_q0 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold2");
                } else {
                    logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                        out_take, gamma_r,
                        impl_->d_cur_p0 + out_off, impl_->d_cur_q0 + out_off,
                        impl_->d_cur_p1 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold4");
                }
            } else {
                if (impl_->active_is_unit_p) {
                    logup_gkr_fold_multi2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_q0, impl_->d_strip_q1, out_take, S, ctx.d_fold_w,
                        impl_->d_cur_q0 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold_multi2");
                } else {
                    logup_gkr_fold_multi4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                        out_take, S, ctx.d_fold_w,
                        impl_->d_cur_p0 + out_off, impl_->d_cur_q0 + out_off,
                        impl_->d_cur_p1 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold_multi4");
                }
            }
        }
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Phase-A round 0 (from slab -> d_cur)
    if (r == 0U) {
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->slab_p0, impl_->slab_q0, impl_->slab_p1, impl_->slab_q1,
            nh, gamma_r, impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
        check_cuda(cudaGetLastError(), "gkr_tree phase_a r0 fold4");
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Resident ping-pong fold in HBM3e (ZERO malloc/free!)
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
// Standalone Per-Layer GPU-Resident LogUp-GKR Session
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
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync sess endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2], ctx.h_scalar_out[3]};
}

// ============================================================================
// GPU LogUp* Pushforward Accumulator (Zero-Copy Cache + Pinned Staging)
// ============================================================================

void cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput> inputs,
                                                  std::span<ExtField> m_push_inout) {
    if (inputs.empty()) return;
    const size_t table_size = m_push_inout.size();
    ARCHZKP_CHECK(table_size >= 1ULL && table_size <= (1ULL << 30));

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    size_t total_n = 0ULL;
    size_t max_n = 0ULL;
    bool any_idx2 = false;
    for (const auto& inp : inputs) {
        const size_t n = inp.idx1_fp.size();
        if (n == 0ULL) continue;
        const bool has_idx2 = !inp.idx2_fp.empty();
        ARCHZKP_CHECK(!has_idx2 || inp.idx2_fp.size() == n);
        ARCHZKP_CHECK(is_pow2_u64(inp.eq_lo.size()) && is_pow2_u64(inp.eq_hi.size()));
        ARCHZKP_CHECK(inp.eq_lo.size() * inp.eq_hi.size() >= n);
        total_n += n;
        max_n = std::max(max_n, n);
        any_idx2 = any_idx2 || has_idx2;
    }
    if (total_n == 0ULL) return;

    constexpr size_t kChunk = 1ULL << 24;
    const size_t alloc_chunk = std::min(max_n, kChunk);

    const uint64_t table_bytes = static_cast<uint64_t>(table_size) * sizeof(ExtField);
    const uint64_t free_vram = cuda_iop_effective_free_vram_bytes();
    const uint64_t work_reserve = static_cast<uint64_t>(alloc_chunk) * sizeof(Fp) * (any_idx2 ? 2ULL : 1ULL) +
                                  (512ULL << 20);
    const uint64_t avail_for_priv = (free_vram > work_reserve) ? (free_vram - work_reserve) : 0ULL;
    const uint64_t priv_budget = std::min<uint64_t>(4ULL << 30, avail_for_priv / 4ULL);

    uint32_t num_warps = 0U;
    if (table_bytes > 0ULL && priv_budget >= 4ULL * table_bytes) {
        const uint64_t max_warps_vram = std::min<uint64_t>(512ULL, priv_budget / table_bytes);
        const uint64_t desired_blocks = std::max<uint64_t>(1ULL, (total_n + 16383ULL) / 16384ULL);
        const uint64_t desired_warps = std::min<uint64_t>(512ULL, desired_blocks * 4ULL);
        num_warps = static_cast<uint32_t>((std::min(max_warps_vram, desired_warps) / 4ULL) * 4ULL);
    }

    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_star d_oob");
    DeviceBuf<Fp> d_idx1;
    DeviceBuf<Fp> d_idx2;
    std::vector<ExtField> h_eq_scaled;

    if (num_warps >= 4U) {
        const uint32_t num_blocks = num_warps / 4U;
        DeviceBuf<ExtField> d_priv(static_cast<size_t>(num_warps) * table_size, "malloc lu_star d_priv");
        ctx.upload_host_to_dev(d_priv.get(), m_push_inout.data(), table_size * sizeof(ExtField), false);
        if (num_warps > 1U) {
            check_cuda(cudaMemsetAsync(d_priv.get() + table_size, 0,
                                       static_cast<size_t>(num_warps - 1U) * table_size * sizeof(ExtField),
                                       ctx.stream),
                       "memset lu_star d_priv replicas");
        }

        for (const auto& inp : inputs) {
            const size_t n = inp.idx1_fp.size();
            if (n == 0ULL) continue;
            const bool has_idx2 = !inp.idx2_fp.empty();
            const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
            const size_t lo_mask = inp.eq_lo.size() - 1ULL;

            ctx.ensure_eq_bufs(inp.eq_lo.size(), inp.eq_hi.size());
            if (inp.eq_hi.size() <= inp.eq_lo.size()) {
                h_eq_scaled.resize(inp.eq_hi.size());
                for (size_t j = 0ULL; j < inp.eq_hi.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_hi[j] * inp.beta;
                }
                ctx.upload_host_to_dev(ctx.d_eq_lo, inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), false);
                ctx.upload_host_to_dev(ctx.d_eq_hi, h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), false);
            } else {
                h_eq_scaled.resize(inp.eq_lo.size());
                for (size_t j = 0ULL; j < inp.eq_lo.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_lo[j] * inp.beta;
                }
                ctx.upload_host_to_dev(ctx.d_eq_lo, h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), false);
                ctx.upload_host_to_dev(ctx.d_eq_hi, inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), false);
            }

            const Fp* c1 = ctx.lookup_cached_dev_ptr(inp.idx1_fp.data(), inp.idx1_fp.size());
            const Fp* c2 = has_idx2 ? ctx.lookup_cached_dev_ptr(inp.idx2_fp.data(), inp.idx2_fp.size()) : nullptr;
            if (c1 != nullptr && (!has_idx2 || c2 != nullptr)) {
                logup_star_pushforward_warp_priv_kernel<<<num_blocks, 128, 0, ctx.stream>>>(
                    c1, inp.scale1, inp.shift, c2, inp.scale2,
                    ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, 0ULL, n,
                    static_cast<uint64_t>(table_size), d_priv.get(), ctx.d_pole);
                check_cuda(cudaGetLastError(), "logup_star_pushforward_warp_priv_kernel");
            } else {
                if (c1 == nullptr) d_idx1.ensure(alloc_chunk, "malloc lu_star d_idx1");
                if (has_idx2 && c2 == nullptr) d_idx2.ensure(alloc_chunk, "malloc lu_star d_idx2");
                for (size_t off = 0ULL; off < n; off += alloc_chunk) {
                    const size_t take = std::min(alloc_chunk, n - off);
                    const Fp* p1 = (c1 != nullptr) ? (c1 + off) : d_idx1.get();
                    if (c1 == nullptr) {
                        ctx.upload_host_to_dev(d_idx1.get(), inp.idx1_fp.data() + off, take * sizeof(Fp), false);
                    }
                    const Fp* p2 = nullptr;
                    if (has_idx2) {
                        p2 = (c2 != nullptr) ? (c2 + off) : d_idx2.get();
                        if (c2 == nullptr) {
                            ctx.upload_host_to_dev(d_idx2.get(), inp.idx2_fp.data() + off, take * sizeof(Fp), false);
                        }
                    }
                    logup_star_pushforward_warp_priv_kernel<<<num_blocks, 128, 0, ctx.stream>>>(
                        p1, inp.scale1, inp.shift, p2, inp.scale2,
                        ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                        static_cast<uint64_t>(table_size), d_priv.get(), ctx.d_pole);
                    check_cuda(cudaGetLastError(), "logup_star_pushforward_warp_priv_kernel");
                }
            }
        }

        const unsigned red_blocks = static_cast<unsigned>(std::min<size_t>((table_size + 255ULL) / 256ULL, 4096ULL));
        reduce_ext_replicas_kernel<<<red_blocks, 256, 0, ctx.stream>>>(
            d_priv.get(), static_cast<uint64_t>(table_size), num_warps);
        check_cuda(cudaGetLastError(), "reduce_ext_replicas_kernel");

        check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_star D2H oob");
        check_cuda(cudaMemcpyAsync(m_push_inout.data(), d_priv.get(),
                                   table_size * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_star D2H m_push");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star warp_priv");
        if (*ctx.h_pole_out != 0U) {
            throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
        }
        return;
    }

    // Low-VRAM fallback: single-table atomic accumulation
    DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush");
    ctx.upload_host_to_dev(d_mpush.get(), m_push_inout.data(), table_size * sizeof(ExtField), false);
    for (const auto& inp : inputs) {
        const size_t n = inp.idx1_fp.size();
        if (n == 0ULL) continue;
        const bool has_idx2 = !inp.idx2_fp.empty();
        const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
        const size_t lo_mask = inp.eq_lo.size() - 1ULL;

        ctx.ensure_eq_bufs(inp.eq_lo.size(), inp.eq_hi.size());
        ctx.upload_host_to_dev(ctx.d_eq_lo, inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), false);

        const Fp* c1 = ctx.lookup_cached_dev_ptr(inp.idx1_fp.data(), inp.idx1_fp.size());
        const Fp* c2 = has_idx2 ? ctx.lookup_cached_dev_ptr(inp.idx2_fp.data(), inp.idx2_fp.size()) : nullptr;
        if (c1 == nullptr) d_idx1.ensure(alloc_chunk, "malloc lu_star d_idx1");
        if (has_idx2 && c2 == nullptr) d_idx2.ensure(alloc_chunk, "malloc lu_star d_idx2");

        for (size_t off = 0ULL; off < n; off += alloc_chunk) {
            const size_t take = std::min(alloc_chunk, n - off);
            const Fp* p1 = (c1 != nullptr) ? (c1 + off) : d_idx1.get();
            if (c1 == nullptr) {
                ctx.upload_host_to_dev(d_idx1.get(), inp.idx1_fp.data() + off, take * sizeof(Fp), false);
            }
            const Fp* p2 = nullptr;
            if (has_idx2) {
                p2 = (c2 != nullptr) ? (c2 + off) : d_idx2.get();
                if (c2 == nullptr) {
                    ctx.upload_host_to_dev(d_idx2.get(), inp.idx2_fp.data() + off, take * sizeof(Fp), false);
                }
            }
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
            logup_star_pushforward_kernel<<<blocks, 256, 0, ctx.stream>>>(
                p1, inp.scale1, inp.shift, p2, inp.scale2,
                ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                inp.beta, static_cast<uint64_t>(table_size), d_mpush.get(), ctx.d_pole);
            check_cuda(cudaGetLastError(), "logup_star_pushforward_kernel");
        }
    }

    check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H oob");
    check_cuda(cudaMemcpyAsync(m_push_inout.data(), d_mpush.get(),
                               table_size * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H m_push");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star atomic");
    if (*ctx.h_pole_out != 0U) {
        throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
    }
}

void cuda_logup_star_accumulate_pushforward(std::span<const Fp> idx1_fp,
                                            Fp scale1,
                                            Fp shift,
                                            std::span<const Fp> idx2_fp,
                                            Fp scale2,
                                            std::span<const ExtField> eq_lo,
                                            std::span<const ExtField> eq_hi,
                                            ExtField beta,
                                            std::span<ExtField> m_push_inout) {
    GpuLogUpStarPushInput one;
    one.idx1_fp = idx1_fp;
    one.scale1 = scale1;
    one.shift = shift;
    one.idx2_fp = idx2_fp;
    one.scale2 = scale2;
    one.eq_lo = eq_lo;
    one.eq_hi = eq_hi;
    one.beta = beta;
    cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput>(&one, 1ULL), m_push_inout);
}

// ============================================================================
// Stateless & Legacy Jagged Sum-Check Helpers
// ============================================================================

void cuda_jagged_sc_round0_eval_chunk(std::span<const Fp> d_fp,
                                      std::span<const ExtField> w_ext,
                                      std::array<ExtField, 3>& evals_out) {
    const size_t len = d_fp.size();
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t pairs = (len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));

    DeviceBuf<Fp> d_d(len, "malloc jag_r0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_r0 w_ext");
    ctx.upload_host_to_dev(d_d.get(), d_fp.data(), len * sizeof(Fp), false);
    ctx.upload_host_to_dev(d_w.get(), w_ext.data(), len * sizeof(ExtField), false);

    jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(d_d.get(), d_w.get(), len, pairs, ctx.d_bout);
    check_cuda(cudaGetLastError(), "jagged_sc_eval_fp_ext_kernel");
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_r0 reduce3");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_r0 out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_r0");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void cuda_jagged_sc_fold0_chunk(std::span<const Fp> d_fp,
                                std::span<const ExtField> w_ext,
                                ExtField gamma0,
                                std::span<ExtField> d_out,
                                std::span<ExtField> w_out) {
    const size_t len = d_fp.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len && d_out.size() == pairs && w_out.size() == pairs);
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    DeviceBuf<Fp> d_d(len, "malloc jag_f0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_f0 w_ext");
    DeviceBuf<ExtField> d_do(pairs, "malloc jag_f0 d_out");
    DeviceBuf<ExtField> d_wo(pairs, "malloc jag_f0 w_out");
    ctx.upload_host_to_dev(d_d.get(), d_fp.data(), len * sizeof(Fp), false);
    ctx.upload_host_to_dev(d_w.get(), w_ext.data(), len * sizeof(ExtField), false);

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        d_d.get(), d_w.get(), len, pairs, gamma0, d_do.get(), d_wo.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_fp_ext_kernel");

    check_cuda(cudaMemcpyAsync(d_out.data(), d_do.get(), pairs * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_f0 d_out");
    check_cuda(cudaMemcpyAsync(w_out.data(), d_wo.get(), pairs * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_f0 w_out");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_f0");
}

struct CudaJaggedSumCheckSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_d, d_cur_w;
    DeviceBuf<ExtField> d_nxt_d, d_nxt_w;
};

uint64_t CudaJaggedSumCheckSession::estimate_vram_bytes(size_t active_len) noexcept {
    const uint64_t cur_bytes = 2ULL * static_cast<uint64_t>(active_len) * sizeof(ExtField);
    const uint64_t nxt_bytes = 2ULL * static_cast<uint64_t>((active_len + 1ULL) >> 1) * sizeof(ExtField);
    return cur_bytes + nxt_bytes + (512ULL << 20);
}

CudaJaggedSumCheckSession::CudaJaggedSumCheckSession(std::span<const ExtField> d_init,
                                                     std::span<const ExtField> w_init)
    : impl_(new Impl()) {
    const size_t n = d_init.size();
    ARCHZKP_CHECK(n >= 1ULL && w_init.size() == n);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    impl_->cur_len = n;
    impl_->d_cur_d.alloc(n, "malloc jag_sess d_cur_d");
    impl_->d_cur_w.alloc(n, "malloc jag_sess d_cur_w");
    ctx.upload_host_to_dev(impl_->d_cur_d.get(), d_init.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_w.get(), w_init.data(), n * sizeof(ExtField), false);
    const size_t pairs = (n + 1ULL) >> 1;
    impl_->d_nxt_d.alloc(pairs, "malloc jag_sess d_nxt_d");
    impl_->d_nxt_w.alloc(pairs, "malloc jag_sess d_nxt_w");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess init");
}

CudaJaggedSumCheckSession::~CudaJaggedSumCheckSession() {
    delete impl_;
}

void CudaJaggedSumCheckSession::eval_round(std::array<ExtField, 3>& evals_out) {
    auto& ctx = iop_ctx();
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, ctx.d_bout);
    check_cuda(cudaGetLastError(), "jagged_sc_eval_ext_ext_kernel");
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_sess reduce3");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess eval");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaJaggedSumCheckSession::fold_round(ExtField gamma_r) {
    auto& ctx = iop_ctx();
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, gamma_r,
        impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_ext_ext_kernel");
    std::swap(impl_->d_cur_d, impl_->d_nxt_d);
    std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    impl_->cur_len = pairs;
}

std::pair<ExtField, ExtField> CudaJaggedSumCheckSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_d.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess d_end");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_w.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess w_end");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

// ============================================================================
// 100% GPU-Resident Multi-Round Factored-Kronecker Jagged Reduction Session
// ============================================================================

struct CudaJaggedReductionSession::Impl {
    static constexpr size_t kChunkElems = 1ULL << 25;  // 32M elems (divisible by 2^7 = 128!)
    static constexpr size_t kCpuTailThresh = 2048ULL;

    struct ExecPlan {
        bool valid = false;
        bool single_chunk = false;
        bool resident_d_fp = false;  // true => D_fp is either cached or uploaded once to d_dense_fp
        uint32_t stream_rounds = 1U; // r_s in [1 .. min(ell, 7)]
        size_t chunk_elems = kChunkElems;
    };

    std::span<const Fp> host_d_fp{};
    const Fp* dense_fp_ptr = nullptr;
    bool dense_fp_cached = false;
    bool single_chunk = false;
    bool resident_d_fp = false;
    size_t n_pack = 0ULL;
    size_t chunk_elems = kChunkElems;
    uint32_t ell = 0U;
    uint32_t stream_rounds = 1U;
    size_t cur_len = 0ULL;
    bool cpu_tail_active = false;
    std::array<ExtField, CudaJaggedReductionSession::kMaxStreamRounds> saved_gammas{};

    std::vector<GpuJaggedTerm1D> terms_1d;
    std::vector<GpuJaggedTerm2D> terms_2d;
    std::vector<ExtField> h_cur_d;
    std::vector<ExtField> h_cur_w;
    std::vector<ExtField> h_nxt_d;
    std::vector<ExtField> h_nxt_w;

    DeviceBuf<ExtField> d_eq_slab;
    DeviceBuf<Fp> d_dense_fp;
    DeviceBuf<Fp> d_chunk_d;
    DeviceBuf<ExtField> d_chunk_w;
    DeviceBuf<ExtField> d_cur_d;
    DeviceBuf<ExtField> d_cur_w;
    DeviceBuf<ExtField> d_nxt_d;
    DeviceBuf<ExtField> d_nxt_w;

    static ExecPlan select_plan(size_t n_pack_in,
                                uint32_t ell_in,
                                size_t eq_slab_elems,
                                uint64_t free_vram,
                                bool d_cached,
                                uint32_t forced_stream_rounds = 0U,
                                bool force_stream_d_fp = false) noexcept {
        ExecPlan p{};
        if (n_pack_in == 0ULL || ell_in == 0U) return p;

        const uint64_t n = static_cast<uint64_t>(n_pack_in);
        const uint64_t eq_b = static_cast<uint64_t>(eq_slab_elems) * sizeof(ExtField);
        const uint64_t d_own_b = d_cached ? 0ULL : (8ULL * n);
        const uint32_t max_rs = std::min(ell_in, kMaxStreamRounds);

        // Fast single-chunk mode when not forced and n_pack <= kChunkElems
        if (forced_stream_rounds == 0U && !force_stream_d_fp && n <= kChunkElems) {
            const uint64_t n_half = (n + 1ULL) >> 1;
            const uint64_t n_quarter = (n_half + 1ULL) >> 1;
            const uint64_t peak_a = d_own_b + 24ULL * n + eq_b + 48ULL * n_half;
            const uint64_t peak_b = (ell_in > 1U) ? (48ULL * n_half + 48ULL * n_quarter) : 0ULL;
            if (free_vram >= std::max(peak_a, peak_b) + (512ULL << 20)) {
                p.valid = true;
                p.single_chunk = true;
                p.resident_d_fp = true;
                p.stream_rounds = 1U;
                p.chunk_elems = n_pack_in;
                return p;
            }
        }

        const size_t csz = (forced_stream_rounds > 0U && n_pack_in <= 65536ULL && n_pack_in > 1024ULL)
                               ? 1024ULL
                               : std::min<size_t>(n_pack_in, kChunkElems);
        const uint64_t headroom = (n > kChunkElems) ? ((2ULL << 30) + (128ULL << 20)) : (256ULL << 20);
        const uint32_t rs_lo = (forced_stream_rounds > 0U) ? std::min(forced_stream_rounds, max_rs) : 1U;
        const uint32_t rs_hi = (forced_stream_rounds > 0U) ? rs_lo : max_rs;

        // Pass 1: Prefer resident D_fp (cached or 1-pass upload to d_dense_fp -> eliminates repeated PCIe H2D!)
        if (!force_stream_d_fp) {
            for (uint32_t rs = rs_lo; rs <= rs_hi; ++rs) {
                const uint64_t mask_m1 = (1ULL << rs) - 1ULL;
                const uint64_t n_res = (n + mask_m1) >> rs;
                const uint64_t n_nxt = (rs < ell_in) ? ((n_res + 1ULL) >> 1) : 0ULL;
                const uint64_t peak_a = d_own_b + 24ULL * csz + eq_b + 48ULL * n_res;
                const uint64_t peak_b = 48ULL * n_res + 48ULL * n_nxt;
                if (free_vram >= std::max(peak_a, peak_b) + headroom) {
                    p.valid = true;
                    p.single_chunk = false;
                    p.resident_d_fp = true;
                    p.stream_rounds = rs;
                    p.chunk_elems = csz;
                    return p;
                }
            }
        }

        // Pass 2: Stream D_fp in compact 32M strips (<= 256 MiB chunk_d) — fits ANY T <= 1024 in <= 15 GiB VRAM!
        for (uint32_t rs = rs_lo; rs <= rs_hi; ++rs) {
            const uint64_t mask_m1 = (1ULL << rs) - 1ULL;
            const uint64_t n_res = (n + mask_m1) >> rs;
            const uint64_t n_nxt = (rs < ell_in) ? ((n_res + 1ULL) >> 1) : 0ULL;
            const uint64_t d_strip_b = d_cached ? 0ULL : (8ULL * csz);
            const uint64_t peak_a = d_strip_b + 24ULL * csz + eq_b + 48ULL * n_res;
            const uint64_t peak_b = 48ULL * n_res + 48ULL * n_nxt;
            if (free_vram >= std::max(peak_a, peak_b) + headroom) {
                p.valid = true;
                p.single_chunk = false;
                p.resident_d_fp = false;
                p.stream_rounds = rs;
                p.chunk_elems = csz;
                return p;
            }
        }

        return p;
    }

    void scatter_w_chunk(uint64_t chunk_start, size_t chunk_len, ExtField* d_w_out, cudaStream_t stream) {
        check_cuda(cudaMemsetAsync(d_w_out, 0, chunk_len * sizeof(ExtField), stream), "memset jag chunk_w");
        const uint64_t chunk_end = chunk_start + static_cast<uint64_t>(chunk_len);
        for (const auto& t : terms_1d) {
            if (t.len == 0ULL) continue;
            const uint64_t t_end = t.start_offset + t.len;
            if (t_end <= chunk_start || t.start_offset >= chunk_end) continue;
            const uint64_t u_lo = (chunk_start > t.start_offset) ? (chunk_start - t.start_offset) : 0ULL;
            const uint64_t u_hi = std::min<uint64_t>(t.len, chunk_end - t.start_offset);
            if (u_hi <= u_lo) continue;
            const uint64_t count = u_hi - u_lo;
            const uint64_t dst_base = (t.start_offset + u_lo) - chunk_start;
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((count + 255ULL) / 256ULL, 4096ULL));
            jagged_scatter_1d_kernel<<<blocks, 256, 0, stream>>>(
                d_eq_slab.get() + t.eq_lo_off, d_eq_slab.get() + t.eq_hi_off,
                t.lo_mask, t.m_lo, u_lo, dst_base, count, d_w_out);
        }
        for (const auto& t : terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL) continue;
            const uint64_t total_2d = t.num_rows_2d * t.row_len_2d;
            const uint64_t t_end = t.start_offset + total_2d;
            if (t_end <= chunk_start || t.start_offset >= chunk_end) continue;
            const uint64_t row_lo = (chunk_start > t.start_offset)
                                        ? ((chunk_start - t.start_offset) / t.row_len_2d)
                                        : 0ULL;
            const uint64_t row_hi = std::min<uint64_t>(
                t.num_rows_2d, (chunk_end - t.start_offset + t.row_len_2d - 1ULL) / t.row_len_2d);
            if (row_lo >= row_hi) continue;
            const uint64_t nrows = row_hi - row_lo;
            const uint64_t max_row_cnt = std::min<uint64_t>(t.row_len_2d, static_cast<uint64_t>(chunk_len));
            const unsigned gx = static_cast<unsigned>(
                std::max<uint64_t>(1ULL, std::min<uint64_t>((max_row_cnt + 255ULL) / 256ULL, 2048ULL)));
            const unsigned gy = static_cast<unsigned>(std::min<uint64_t>(nrows, 32768ULL));
            jagged_scatter_2d_kernel<<<dim3(gx, gy, 1U), 256, 0, stream>>>(
                d_eq_slab.get() + t.eq_rows_off, d_eq_slab.get() + t.eq_clo_off, d_eq_slab.get() + t.eq_chi_off,
                t.clo_mask, t.m_lo, t.start_offset, t.row_len_2d, row_lo, row_hi, chunk_start, chunk_end, d_w_out);
        }
        check_cuda(cudaGetLastError(), "jagged_scatter_kernel");
    }

    const Fp* prepare_chunk_d_fp(size_t off, size_t take, bool is_first_pass, IopGpuContext& ctx) {
        if (dense_fp_cached) {
            return dense_fp_ptr + off;
        }
        if (resident_d_fp) {
            if (is_first_pass) {
                ctx.upload_host_to_dev(d_dense_fp.get() + off, host_d_fp.data() + off, take * sizeof(Fp), false);
            }
            return d_dense_fp.get() + off;
        }
        ctx.upload_host_to_dev(d_chunk_d.get(), host_d_fp.data() + off, take * sizeof(Fp), false);
        return d_chunk_d.get();
    }

    void maybe_enter_cpu_tail() {
        if (cpu_tail_active || cur_len > kCpuTailThresh) return;
        auto& ctx = iop_ctx();
        h_cur_d.resize(cur_len);
        h_cur_w.resize(cur_len);
        check_cuda(cudaMemcpyAsync(h_cur_d.data(), d_cur_d.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail d");
        check_cuda(cudaMemcpyAsync(h_cur_w.data(), d_cur_w.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail w");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag cpu_tail");
        d_cur_d.reset();
        d_cur_w.reset();
        d_nxt_d.reset();
        d_nxt_w.reset();
        cpu_tail_active = true;
    }

    void fetch_acc3(std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag acc3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag acc3");
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }
};

bool CudaJaggedReductionSession::can_fit_vram(size_t n_pack,
                                              uint32_t ell,
                                              size_t eq_slab_elems,
                                              const Fp* host_d_fp) noexcept {
    const bool cached = (host_d_fp != nullptr) && (iop_ctx().lookup_cached_dev_ptr(host_d_fp, n_pack) != nullptr);
    const auto plan = Impl::select_plan(n_pack, ell, eq_slab_elems, cuda_iop_effective_free_vram_bytes(), cached);
    return plan.valid;
}

CudaJaggedReductionSession::CudaJaggedReductionSession(std::span<const Fp> d_dense_fp,
                                                       uint32_t ell,
                                                       const GpuJaggedWeightPlan& plan,
                                                       uint32_t forced_stream_rounds,
                                                       bool force_stream_d_fp)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(!d_dense_fp.empty() && ell >= 1U);
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    // Release idle IOP arena (up to 20 GiB) before JaggedReduction so we get maximum HBM3 headroom!
    if (!ctx.arena_in_use && ctx.d_arena != nullptr) {
        ctx.release_scratch();
    }

    impl_->host_d_fp = d_dense_fp;
    impl_->n_pack = d_dense_fp.size();
    impl_->ell = ell;
    impl_->terms_1d = plan.terms_1d;
    impl_->terms_2d = plan.terms_2d;

    const Fp* cached_d = force_stream_d_fp ? nullptr : ctx.lookup_cached_dev_ptr(d_dense_fp.data(), d_dense_fp.size());
    const auto exec = Impl::select_plan(
        impl_->n_pack, ell, plan.eq_slab.size(), cuda_iop_effective_free_vram_bytes(),
        cached_d != nullptr, forced_stream_rounds, force_stream_d_fp);
    ARCHZKP_CHECK(exec.valid);

    impl_->single_chunk = exec.single_chunk;
    impl_->resident_d_fp = exec.resident_d_fp;
    impl_->stream_rounds = exec.stream_rounds;
    impl_->chunk_elems = exec.chunk_elems;
    impl_->dense_fp_cached = (cached_d != nullptr);
    impl_->dense_fp_ptr = cached_d;

    if (!plan.eq_slab.empty()) {
        impl_->d_eq_slab.alloc(plan.eq_slab.size(), "malloc jag_red d_eq_slab");
        ctx.upload_host_to_dev(impl_->d_eq_slab.get(), plan.eq_slab.data(),
                               plan.eq_slab.size() * sizeof(ExtField), false);
    }

    if (impl_->single_chunk) {
        impl_->d_chunk_w.alloc(impl_->n_pack, "malloc jag_red d_chunk_w");
        impl_->scatter_w_chunk(0ULL, impl_->n_pack, impl_->d_chunk_w.get(), ctx.stream);
        if (!impl_->dense_fp_cached) {
            impl_->d_dense_fp.alloc(impl_->n_pack, "malloc jag_red d_dense_fp");
            impl_->dense_fp_ptr = impl_->d_dense_fp.get();
            ctx.upload_host_to_dev(impl_->d_dense_fp.get(), d_dense_fp.data(), impl_->n_pack * sizeof(Fp), false);
        }
    } else if (impl_->resident_d_fp) {
        if (!impl_->dense_fp_cached) {
            impl_->d_dense_fp.alloc(impl_->n_pack, "malloc jag_red d_dense_fp");
            impl_->dense_fp_ptr = impl_->d_dense_fp.get();
        }
        impl_->d_chunk_w.alloc(impl_->chunk_elems, "malloc jag_red d_chunk_w");
    } else {
        if (!impl_->dense_fp_cached) {
            impl_->d_chunk_d.alloc(impl_->chunk_elems, "malloc jag_red d_chunk_d");
        }
        impl_->d_chunk_w.alloc(impl_->chunk_elems, "malloc jag_red d_chunk_w");
    }
}

CudaJaggedReductionSession::~CudaJaggedReductionSession() = default;

uint32_t CudaJaggedReductionSession::stream_rounds() const noexcept {
    return impl_->stream_rounds;
}

void CudaJaggedReductionSession::eval_round(uint32_t r, std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        ExtField f0 = ExtField::zero();
        ExtField f1 = ExtField::zero();
        ExtField f2 = ExtField::zero();
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField d2 = (d1 + d1) - d0;
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            const ExtField w2 = (w1 + w1) - w0;
            f0 += d0 * w0;
            f1 += d1 * w1;
            f2 += d2 * w2;
        }
        evals_out = {f0, f1, f2};
        return;
    }

    auto& ctx = iop_ctx();

    if (r < impl_->stream_rounds) {
        check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset jag_red acc3");

        if (r == 0U && impl_->single_chunk) {
            const size_t pairs = (impl_->n_pack + 1ULL) >> 1;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
            jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                impl_->dense_fp_ptr, impl_->d_chunk_w.get(), impl_->n_pack, pairs, ctx.d_bout);
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
            check_cuda(cudaGetLastError(), "jag_red single eval0");
            impl_->fetch_acc3(evals_out);
            return;
        }

        if (r >= 1U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), r));
        }

        const size_t pair_mask = (size_t(1) << (r + 1U)) - 1ULL;
        for (size_t off = 0ULL; off < impl_->n_pack; off += impl_->chunk_elems) {
            const size_t take = std::min(impl_->chunk_elems, impl_->n_pack - off);
            const Fp* d_ptr = impl_->prepare_chunk_d_fp(off, take, /*is_first_pass=*/(r == 0U), ctx);
            impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), ctx.stream);

            if (r == 0U) {
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    d_ptr, impl_->d_chunk_w.get(), take, pairs, ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval0");
            } else {
                const size_t pairs = (take + pair_mask) >> (r + 1U);
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                jagged_sc_eval_folded_r_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    d_ptr, impl_->d_chunk_w.get(), take, pairs, r, ctx.d_fold_w, ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval_folded_r");
            }
        }
        impl_->fetch_acc3(evals_out);
        return;
    }

    // Resident HBM3 round r >= stream_rounds
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, ctx.d_bout);
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_red resident eval");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red resident out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red resident eval");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaJaggedReductionSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        impl_->h_nxt_d.resize(pairs);
        impl_->h_nxt_w.resize(pairs);
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            impl_->h_nxt_d[i] = d0 + gamma_r * (d1 - d0);
            impl_->h_nxt_w[i] = w0 + gamma_r * (w1 - w0);
        }
        impl_->h_cur_d.swap(impl_->h_nxt_d);
        impl_->h_cur_w.swap(impl_->h_nxt_w);
        impl_->cur_len = pairs;
        return;
    }

    auto& ctx = iop_ctx();

    if (r < impl_->stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->stream_rounds) {
            return;
        }

        const uint32_t rs = impl_->stream_rounds;
        const size_t rs_mask = (size_t(1) << rs) - 1ULL;
        const size_t n_res = (impl_->n_pack + rs_mask) >> rs;
        impl_->d_cur_d.alloc(n_res, "malloc jag_red d_cur_d");
        impl_->d_cur_w.alloc(n_res, "malloc jag_red d_cur_w");

        if (impl_->single_chunk) {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n_res + 255ULL) / 256ULL, 65535ULL));
            jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                impl_->dense_fp_ptr, impl_->d_chunk_w.get(), impl_->n_pack, n_res, gamma_r,
                impl_->d_cur_d.get(), impl_->d_cur_w.get());
            check_cuda(cudaGetLastError(), "jag_red single fold0");
        } else {
            if (rs >= 2U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), rs));
            }
            for (size_t off = 0ULL; off < impl_->n_pack; off += impl_->chunk_elems) {
                const size_t take = std::min(impl_->chunk_elems, impl_->n_pack - off);
                const size_t out_off = off >> rs;
                const size_t out_count = (take + rs_mask) >> rs;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>((out_count + 255ULL) / 256ULL, 65535ULL));
                const Fp* d_ptr = impl_->prepare_chunk_d_fp(off, take, /*is_first_pass=*/false, ctx);
                impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), ctx.stream);

                if (rs == 1U) {
                    jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        d_ptr, impl_->d_chunk_w.get(), take, out_count, gamma_r,
                        impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off);
                    check_cuda(cudaGetLastError(), "jag_red stream fold1");
                } else {
                    jagged_sc_fold_r_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        d_ptr, impl_->d_chunk_w.get(), take, out_count, rs, ctx.d_fold_w,
                        impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off);
                    check_cuda(cudaGetLastError(), "jag_red stream fold_r");
                }
            }
        }

        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red stream fold");
        impl_->d_dense_fp.reset();
        impl_->d_chunk_d.reset();
        impl_->d_chunk_w.reset();
        impl_->d_eq_slab.reset();
        impl_->cur_len = n_res;
        impl_->maybe_enter_cpu_tail();
        if (!impl_->cpu_tail_active && r + 1U < impl_->ell) {
            const size_t nxt_cap = (impl_->cur_len + 1ULL) >> 1;
            impl_->d_nxt_d.alloc(nxt_cap, "malloc jag_red d_nxt_d");
            impl_->d_nxt_w.alloc(nxt_cap, "malloc jag_red d_nxt_w");
        }
        return;
    }

    // Resident HBM3 fold
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, gamma_r,
        impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    check_cuda(cudaGetLastError(), "jag_red resident fold");
    std::swap(impl_->d_cur_d, impl_->d_nxt_d);
    std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    impl_->cur_len = pairs;
    impl_->maybe_enter_cpu_tail();
}

std::pair<ExtField, ExtField> CudaJaggedReductionSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    if (impl_->cpu_tail_active) {
        ARCHZKP_CHECK(impl_->h_cur_d.size() == 1ULL && impl_->h_cur_w.size() == 1ULL);
        return {impl_->h_cur_d[0], impl_->h_cur_w[0]};
    }
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_d.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red d_end");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_w.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red w_end");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

}  // namespace archzkp::cuda
