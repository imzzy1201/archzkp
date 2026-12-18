#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace archzkp::detail {
void fill_tree1_multiplicities(const StaticModelBundle&, const BatchWitnessBus&,
                               const std::array<std::span<uint32_t>, 6>&);
}

namespace archzkp::cuda {

namespace {

inline constexpr size_t kMinVramHeadroom = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
cudaError_t cuda_malloc_with_reclaim(T** dst, size_t bytes) noexcept {
    auto status = cudaMalloc(dst, bytes);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        cuda_iop_release_device_scratch();
        release_gpu_arena();
        status = cudaMalloc(dst, bytes);
    }
    if (status != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return status;
}

template <typename T>
bool try_cuda_alloc(T** dst, size_t bytes, const char* what) {
    const auto status = cuda_malloc_with_reclaim(dst, bytes);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return false;
    }
    check_cuda(status, what);
    return true;
}

inline size_t available_vram_budget() noexcept {
    const size_t free_b = cuda_pools_free_vram_bytes();
    if (free_b <= kMinVramHeadroom) {
        return 0ULL;
    }
    return std::min<size_t>(kMaxChunkBytes, (free_b - kMinVramHeadroom) / 2ULL);
}

inline uint32_t host_log2_pow2(uint32_t x) noexcept {
    uint32_t k = 0U;
    while ((1U << k) < x) ++k;
    return k;
}

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline bool pools_cuda_profile_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("ARCHZKP_PROFILE");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
}

inline void set_max_smem_carveout_once(const void* fn, std::atomic<bool>& configured) noexcept {
    if (!configured.exchange(true, std::memory_order_relaxed)) {
        (void)cudaFuncSetAttribute(
            fn,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
    }
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) { alloc(count, what); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    void alloc(size_t count, const char* what) {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
        if (count > 0) {
            check_cuda(cuda_malloc_with_reclaim(&ptr, count * sizeof(T)), what);
        }
    }
    ~DeviceBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    T* get() const noexcept { return ptr; }
};

struct ScopedPoolsScratchGuard {
    uint32_t* depth_ptr = nullptr;
    ScopedPoolsScratchGuard() = default;
    ScopedPoolsScratchGuard(const ScopedPoolsScratchGuard&) = delete;
    ScopedPoolsScratchGuard& operator=(const ScopedPoolsScratchGuard&) = delete;
    ScopedPoolsScratchGuard(ScopedPoolsScratchGuard&& o) noexcept : depth_ptr(o.depth_ptr) {
        o.depth_ptr = nullptr;
    }
    ScopedPoolsScratchGuard& operator=(ScopedPoolsScratchGuard&&) = delete;
    void arm(uint32_t& depth) noexcept {
        if (depth_ptr == nullptr) {
            depth_ptr = &depth;
            ++(*depth_ptr);
        }
    }
    void reset() noexcept {
        if (depth_ptr != nullptr) {
            --(*depth_ptr);
            depth_ptr = nullptr;
        }
    }
    ~ScopedPoolsScratchGuard() noexcept { reset(); }
};

// Reusable double-buffered pinned host staging + device scratch arena for pools_stream.cu.
// Eliminates hundreds of synchronous cudaMalloc/cudaFree stalls and saturates PCIe Gen5 H2D/D2H!
struct PoolsGpuContext {
    static constexpr size_t kMaxPinInBytes = 64ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxPinOutBytes = 16ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxRetainScratchBytes = 256ULL * 1024ULL * 1024ULL;

    bool initialized = false;
    cudaStream_t streams[2] = {nullptr, nullptr};
    cudaEvent_t done_ev[2] = {nullptr, nullptr};

    uint8_t* h_pin_in[2] = {nullptr, nullptr};
    size_t h_pin_in_cap = 0ULL;
    uint8_t* h_pin_out0[2] = {nullptr, nullptr};
    uint8_t* h_pin_out1[2] = {nullptr, nullptr};
    size_t h_pin_out0_cap = 0ULL;
    size_t h_pin_out1_cap = 0ULL;

    uint8_t* d_scratch = nullptr;
    size_t d_scratch_cap = 0ULL;
    uint32_t scratch_in_use_depth = 0U;

    void ensure_streams() {
        if (!initialized) {
            cuda_ensure_vram_envelope();
            for (int s = 0; s < 2; ++s) {
                check_cuda(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking), "pools/streamCreate");
                check_cuda(cudaEventCreateWithFlags(&done_ev[s], cudaEventDisableTiming), "pools/eventCreate");
            }
            initialized = true;
        }
    }

    void ensure_pin_in(size_t need) {
        const size_t target = std::min<size_t>(kMaxPinInBytes, std::max<size_t>(need, 4ULL << 20));
        if (target <= h_pin_in_cap) return;
        sync_streams();
        for (int s = 0; s < 2; ++s) {
            if (h_pin_in[s] != nullptr) {
                (void)cudaFreeHost(h_pin_in[s]);
                h_pin_in[s] = nullptr;
            }
        }
        h_pin_in_cap = 0ULL;
        for (int s = 0; s < 2; ++s) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pin_in[s]), target, cudaHostAllocDefault),
                       "pools/hostAlloc pin_in");
        }
        h_pin_in_cap = target;
    }

    void ensure_pin_out0(size_t need) {
        const size_t target = std::min<size_t>(kMaxPinOutBytes, std::max<size_t>(need, 1ULL << 20));
        if (target <= h_pin_out0_cap) return;
        sync_streams();
        for (int s = 0; s < 2; ++s) {
            if (h_pin_out0[s] != nullptr) {
                (void)cudaFreeHost(h_pin_out0[s]);
                h_pin_out0[s] = nullptr;
            }
        }
        h_pin_out0_cap = 0ULL;
        for (int s = 0; s < 2; ++s) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pin_out0[s]), target, cudaHostAllocDefault),
                       "pools/hostAlloc pin_out0");
        }
        h_pin_out0_cap = target;
    }

    void ensure_pin_out1(size_t need) {
        const size_t target = std::min<size_t>(kMaxPinOutBytes, std::max<size_t>(need, 1ULL << 20));
        if (target <= h_pin_out1_cap) return;
        sync_streams();
        for (int s = 0; s < 2; ++s) {
            if (h_pin_out1[s] != nullptr) {
                (void)cudaFreeHost(h_pin_out1[s]);
                h_pin_out1[s] = nullptr;
            }
        }
        h_pin_out1_cap = 0ULL;
        for (int s = 0; s < 2; ++s) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pin_out1[s]), target, cudaHostAllocDefault),
                       "pools/hostAlloc pin_out1");
        }
        h_pin_out1_cap = target;
    }

    uint8_t* acquire_scratch(size_t need,
                             DeviceBuf<uint8_t>& temp_overflow,
                             ScopedPoolsScratchGuard& scratch_guard) {
        scratch_guard.reset();
        if (need == 0ULL) return nullptr;
        if (scratch_in_use_depth == 0U) {
            if (need <= d_scratch_cap && d_scratch != nullptr) {
                scratch_guard.arm(scratch_in_use_depth);
                return d_scratch;
            }
            if (need <= kMaxRetainScratchBytes) {
                sync_streams();
                (void)cudaStreamSynchronize(nullptr);
                if (d_scratch != nullptr) {
                    (void)cudaFree(d_scratch);
                    d_scratch = nullptr;
                    d_scratch_cap = 0ULL;
                }
                const size_t alloc_b = align256(std::max<size_t>(need, 16ULL << 20));
                check_cuda(cuda_malloc_with_reclaim(reinterpret_cast<void**>(&d_scratch), alloc_b),
                           "pools/malloc d_scratch");
                d_scratch_cap = alloc_b;
                scratch_guard.arm(scratch_in_use_depth);
                return d_scratch;
            }
        }
        temp_overflow.alloc(need, "pools/malloc temp_scratch");
        return temp_overflow.get();
    }

    uint8_t* try_acquire_scratch(size_t need,
                                 size_t reserve,
                                 DeviceBuf<uint8_t>& overflow,
                                 ScopedPoolsScratchGuard& scratch_guard) {
        scratch_guard.reset();
        if (need == 0ULL) return nullptr;
        if (scratch_in_use_depth == 0U) {
            if (need <= d_scratch_cap && d_scratch != nullptr) {
                if (cuda_pools_free_vram_bytes() < reserve) return nullptr;
                scratch_guard.arm(scratch_in_use_depth);
                return d_scratch;
            }
            if (need <= kMaxRetainScratchBytes) {
                const size_t bytes = align256(std::max<size_t>(need, 16ULL << 20U));
                if (cuda_query_free_vram_bytes_with_reclaim(d_scratch_cap) < bytes + reserve) return nullptr;
                release_device_scratch();
                if (!try_cuda_alloc(&d_scratch, bytes, "pools/malloc d_scratch")) return nullptr;
                d_scratch_cap = bytes;
                scratch_guard.arm(scratch_in_use_depth);
                return d_scratch;
            }
        }
        if (cuda_pools_free_vram_bytes() < need + reserve) return nullptr;
        return try_cuda_alloc(&overflow.ptr, need, "pools/malloc temp_scratch") ? overflow.get() : nullptr;
    }

    void sync_streams() noexcept {
        if (initialized) {
            for (int s = 0; s < 2; ++s) {
                if (streams[s] != nullptr) (void)cudaStreamSynchronize(streams[s]);
            }
        }
    }

    void release_device_scratch() noexcept {
        if (scratch_in_use_depth == 0U && d_scratch != nullptr) {
            sync_streams();
            (void)cudaStreamSynchronize(nullptr);
            (void)cudaFree(d_scratch);
            d_scratch = nullptr;
            d_scratch_cap = 0ULL;
        }
    }

    void release() noexcept {
        sync_streams();
        release_device_scratch();
        for (int s = 0; s < 2; ++s) {
            if (h_pin_in[s] != nullptr) {
                (void)cudaFreeHost(h_pin_in[s]);
                h_pin_in[s] = nullptr;
            }
            if (h_pin_out0[s] != nullptr) {
                (void)cudaFreeHost(h_pin_out0[s]);
                h_pin_out0[s] = nullptr;
            }
            if (h_pin_out1[s] != nullptr) {
                (void)cudaFreeHost(h_pin_out1[s]);
                h_pin_out1[s] = nullptr;
            }
            if (done_ev[s] != nullptr) {
                (void)cudaEventDestroy(done_ev[s]);
                done_ev[s] = nullptr;
            }
            if (streams[s] != nullptr) {
                (void)cudaStreamDestroy(streams[s]);
                streams[s] = nullptr;
            }
        }
        h_pin_in_cap = 0ULL;
        h_pin_out0_cap = 0ULL;
        h_pin_out1_cap = 0ULL;
        initialized = false;
    }
};

PoolsGpuContext& pools_ctx() {
    static PoolsGpuContext* g_ctx = new PoolsGpuContext();
    return *g_ctx;
}

std::atomic<bool>& pools_arena_flag() noexcept {
    static std::atomic<bool> flag = []() noexcept {
        const char* env = std::getenv("ARCHZKP_GPU_ARENA");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return flag;
}

std::shared_ptr<uint8_t> allocate_thp_host_bytes(size_t bytes) {
    if (bytes == 0ULL) return {};
    constexpr size_t kThpAlign = 2ULL << 20U;
    if (bytes >= kThpAlign) {
        const size_t alloc_bytes = ((bytes + kThpAlign - 1ULL) / kThpAlign) * kThpAlign;
        void* raw = nullptr;
#if defined(_WIN32)
        raw = _aligned_malloc(alloc_bytes, kThpAlign);
#else
        if (posix_memalign(&raw, kThpAlign, alloc_bytes) != 0) {
            raw = nullptr;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (raw != nullptr) {
            (void)madvise(raw, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
#endif
        if (raw == nullptr) {
            throw std::bad_alloc();
        }
        return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(raw), [](uint8_t* p) noexcept {
            if (p != nullptr) {
#if defined(_WIN32)
                _aligned_free(p);
#else
                std::free(p);
#endif
            }
        });
    }
    std::shared_ptr<uint8_t[]> arr(new uint8_t[bytes]);
    uint8_t* ptr = arr.get();
    return std::shared_ptr<uint8_t>(std::move(arr), ptr);
}

struct PoolsStreamSyncGuard {
    PoolsGpuContext& ctx;
    bool active = true;
    ~PoolsStreamSyncGuard() {
        if (active) ctx.sync_streams();
    }
};

struct BumpAlloc {
    uint8_t* base = nullptr;
    size_t off = 0ULL;

    template <typename T>
    T* take(size_t count) noexcept {
        off = align256(off);
        T* p = reinterpret_cast<T*>(base + off);
        off += count * sizeof(T);
        return p;
    }
};

constexpr size_t kFoldWSafetyReserve = 64ULL << 20U;
constexpr size_t kFoldWRetainHeadroom = 512ULL << 20U;

struct FoldWWorkspace {
    size_t in_per_row;
    size_t out_per_row;
    uint32_t rows;
    size_t input_bytes;
    size_t output_bytes;

    FoldWWorkspace(uint32_t R_cap, uint32_t D, size_t weight_width, bool resident)
        : in_per_row(static_cast<size_t>(D) * D * weight_width),
          out_per_row(static_cast<size_t>(D) * sizeof(ExtField)),
          rows(static_cast<uint32_t>(std::min<size_t>(R_cap, std::min(
              resident ? static_cast<size_t>(R_cap)
                       : std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / in_per_row),
              std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_row))))),
          input_bytes(resident ? 0 : rows * in_per_row),
          output_bytes(rows * out_per_row) {}

    size_t scratch_bytes(bool retain_mm) const noexcept {
        return 2ULL * (align256(out_per_row) + align256(input_bytes) +
                       (retain_mm ? 1ULL : 2ULL) * align256(output_bytes));
    }
};

struct GpuLinBarCacheImpl {
    ExtField* d_x_bar = nullptr;
    uint32_t x_S = 0U;
    uint32_t x_D = 0U;
    ExtField* d_w_bar = nullptr;
    uint32_t w_R = 0U;
    uint32_t w_D = 0U;
    DeviceBuf<ExtField> mm_bars;
    size_t mm_bar_elems = 0ULL;

    void release() noexcept {
        if (d_x_bar != nullptr) {
            (void)cudaFree(d_x_bar);
            d_x_bar = nullptr;
        }
        if (d_w_bar != nullptr) {
            (void)cudaFree(d_w_bar);
            d_w_bar = nullptr;
        }
        x_S = x_D = w_R = w_D = 0U;
    }
    ~GpuLinBarCacheImpl() { release(); }
};

__device__ __forceinline__ Fp dev_fp_from_signed(int64_t v) noexcept {
    return Fp::from_raw_unchecked(signed_to_fp_raw(v));
}

__device__ __forceinline__ ExtField warp_reduce_sum_ext(ExtField v) noexcept {
    constexpr unsigned kMask = 0xFFFFFFFFU;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t r0 = __shfl_down_sync(kMask, v.c0.v, offset);
        const uint64_t r1 = __shfl_down_sync(kMask, v.c1.v, offset);
        const uint64_t r2 = __shfl_down_sync(kMask, v.c2.v, offset);
        v += ExtField(Fp::from_raw_unchecked(r0),
                      Fp::from_raw_unchecked(r1),
                      Fp::from_raw_unchecked(r2));
    }
    return v;
}

__device__ __forceinline__ ExtField warp_inclusive_scan_ext(ExtField v, uint32_t lane) noexcept {
    constexpr unsigned kMask = 0xFFFFFFFFU;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint64_t r0 = __shfl_up_sync(kMask, v.c0.v, offset);
        const uint64_t r1 = __shfl_up_sync(kMask, v.c1.v, offset);
        const uint64_t r2 = __shfl_up_sync(kMask, v.c2.v, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
            v += ExtField(Fp::from_raw_unchecked(r0),
                          Fp::from_raw_unchecked(r1),
                          Fp::from_raw_unchecked(r2));
        }
    }
    return v;
}

__device__ __forceinline__ ExtField warp_broadcast_ext(ExtField v, int src_lane) noexcept {
    constexpr unsigned kMask = 0xFFFFFFFFU;
    const uint64_t r0 = __shfl_sync(kMask, v.c0.v, src_lane);
    const uint64_t r1 = __shfl_sync(kMask, v.c1.v, src_lane);
    const uint64_t r2 = __shfl_sync(kMask, v.c2.v, src_lane);
    return ExtField(Fp::from_raw_unchecked(r0),
                    Fp::from_raw_unchecked(r1),
                    Fp::from_raw_unchecked(r2));
}

__device__ __forceinline__ ExtField block_reduce_sum_ext(ExtField v, ExtField* s_warp) noexcept {
    v = warp_reduce_sum_ext(v);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[wid] = v;
    }
    __syncthreads();
    if (wid == 0U) {
        ExtField wv = (lane < (blockDim.x >> 5U)) ? s_warp[lane] : ExtField::zero();
        constexpr unsigned kMask = 0xFFFFFFFFU;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const uint64_t r0 = __shfl_down_sync(kMask, wv.c0.v, offset);
            const uint64_t r1 = __shfl_down_sync(kMask, wv.c1.v, offset);
            const uint64_t r2 = __shfl_down_sync(kMask, wv.c2.v, offset);
            wv += ExtField(Fp::from_raw_unchecked(r0),
                           Fp::from_raw_unchecked(r1),
                           Fp::from_raw_unchecked(r2));
        }
        return wv;
    }
    return ExtField::zero();
}

__device__ __forceinline__ void dev_sat_round_shift12_elem(int64_t acc,
                                                           Fp& y_lo,
                                                           Fp& y_hi,
                                                           Fp& r_out,
                                                           Fp& s_out,
                                                           Fp& d0,
                                                           Fp& d1,
                                                           Fp& d2) noexcept {
    const int64_t num = acc + Q12_HALF;
    const int64_t q_raw = num >> Q12_SHIFT;
    const uint64_t rem = static_cast<uint64_t>(num - (q_raw << Q12_SHIFT));

    int64_t y = q_raw;
    uint64_t s = 0ULL;
    uint64_t d = 0ULL;
    if (q_raw > INT24_MAX) {
        y = INT24_MAX;
        s = 0ULL;
        d = static_cast<uint64_t>(q_raw - INT24_MAX);
    } else if (q_raw < INT24_MIN) {
        y = INT24_MIN;
        s = 1ULL;
        d = static_cast<uint64_t>(INT24_MIN - q_raw);
    }
    const uint64_t y_u24 = static_cast<uint64_t>(y + INT24_MAX + 1LL);
    y_lo = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    y_hi = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
    r_out = Fp::from_raw_unchecked(rem);
    s_out = Fp::from_raw_unchecked(s);
    d0 = Fp::from_raw_unchecked(d & 0xFFFFULL);
    d1 = Fp::from_raw_unchecked((d >> 16) & 0xFFFFULL);
    d2 = Fp::from_raw_unchecked((d >> 32) & 0xFFFFULL);
}

__device__ __forceinline__ void dev_clamp_int24_elem(int64_t z,
                                                     Fp& y_lo,
                                                     Fp& y_hi,
                                                     Fp& s_out,
                                                     Fp& d0,
                                                     Fp& d1) noexcept {
    int64_t y = z;
    uint64_t s = 0ULL;
    uint64_t d = 0ULL;
    if (z > INT24_MAX) {
        y = INT24_MAX;
        s = 0ULL;
        d = static_cast<uint64_t>(z - INT24_MAX);
    } else if (z < INT24_MIN) {
        y = INT24_MIN;
        s = 1ULL;
        d = static_cast<uint64_t>(INT24_MIN - z);
    }
    const uint64_t y_u24 = static_cast<uint64_t>(y + INT24_MAX + 1LL);
    y_lo = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    y_hi = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
    s_out = Fp::from_raw_unchecked(s);
    d0 = Fp::from_raw_unchecked(d & 0xFFFFULL);
    d1 = Fp::from_raw_unchecked((d >> 16) & 0xFFFFULL);
}

// ============================================================================
// 1. Coalesced Warp/Block-Cooperative & Hopper INT8 IMMA AuthFold Kernels (0 B Spills)
// ============================================================================

// Overflow proofs for mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 over K <= 4096:
//   Each element product: u8 in [0, 255], s8 in [-128, 127] => |prod| <= 255 * 128 = 32,640.
//   Sum over K <= 4096 elements: |acc32| <= 4096 * 32,640 = 133,693,440 << INT32_MAX (2,147,483,647).
//   Combine 3 weight bytes (b0 + 2^8*b1 + 2^16*b2_u8):
//     |term64| <= 133,693,440 * (1 + 256 + 65536) = 8,796,093,022,208 << INT64_MAX.
//   Combine 4 int32 bytes (b0 + 2^8*b1 + 2^16*b2 + 2^24*b3_u8):
//     |term64| <= 133,693,440 * (1 + 256 + 65536 + 16777216) = 2.25e15 << INT64_MAX.
static_assert(255ULL * 128ULL * 4096ULL <= static_cast<uint64_t>(INT32_MAX),
              "IMMA u8*s8 int32 accumulator cannot overflow for K <= 4096");
static_assert(255ULL * 128ULL * 4096ULL * (1ULL + 256ULL + 65536ULL + 16777216ULL) <=
                  static_cast<uint64_t>(INT64_MAX),
              "IMMA int64 byte-plane recombination cannot overflow for K <= 4096");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void pools_mma_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Host helper: decompose 1 or 2 ExtField eq arrays of length K (multiple of 32) into balanced
// signed int8 slices e[0..8] (sum_{j=0}^8 e[j]*2^{8j} == v exact for all uint64_t v) packed for
// mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 B-operand loads:
//   layout: [tile in 0..num_limbs][kt in 0..K/32-1][col in 0..7][w in 0..7] (uint32_t of 4 s8 bytes)
// Also returns sum_{k=0}^{K-1} eq[k] for exact single-subtraction unsigned-MSB bias removal.
static void pack_ext_eq_s8_for_imma(std::span<const ExtField> eq0,
                                    std::span<const ExtField> eq1,
                                    std::vector<uint32_t>& packed_b,
                                    ExtField& sum0_out,
                                    ExtField& sum1_out) {
    const uint32_t K = static_cast<uint32_t>(eq0.size());
    const bool dual = !eq1.empty();
    ARCHZKP_CHECK(K >= 32U && (K & 31U) == 0U && (!dual || eq1.size() == K));
    const uint32_t num_limbs = dual ? 6U : 3U;
    const uint32_t num_tiles = num_limbs + 1U;
    const uint32_t num_kt = K >> 5U;
    packed_b.assign(static_cast<size_t>(num_tiles) * num_kt * 64ULL, 0U);

    sum0_out = ExtField::zero();
    sum1_out = ExtField::zero();
    for (uint32_t k = 0U; k < K; ++k) {
        sum0_out += eq0[k];
        if (dual) sum1_out += eq1[k];
        const uint32_t kt = k >> 5U;
        const uint32_t kl = k & 31U;
        const uint32_t w = kl >> 2U;
        const uint32_t sh = (kl & 3U) << 3U;
        const uint64_t limbs[6] = {
            eq0[k].c0.v, eq0[k].c1.v, eq0[k].c2.v,
            dual ? eq1[k].c0.v : 0ULL,
            dual ? eq1[k].c1.v : 0ULL,
            dual ? eq1[k].c2.v : 0ULL,
        };
        for (uint32_t m = 0U; m < num_limbs; ++m) {
            const uint64_t v = limbs[m];
            int32_t carry = 0;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const int32_t t = static_cast<int32_t>((v >> (8U * j)) & 0xFFULL) + carry;
                int8_t ej;
                if (t >= 128) {
                    ej = static_cast<int8_t>(t - 256);
                    carry = 1;
                } else {
                    ej = static_cast<int8_t>(t);
                    carry = 0;
                }
                const size_t idx = ((static_cast<size_t>(m) * num_kt + kt) * 8ULL + j) * 8ULL + w;
                packed_b[idx] |= static_cast<uint32_t>(static_cast<uint8_t>(ej)) << sh;
            }
            const size_t idx8 = ((static_cast<size_t>(num_limbs) * num_kt + kt) * 8ULL + m) * 8ULL + w;
            packed_b[idx8] |= static_cast<uint32_t>(static_cast<uint8_t>(carry)) << sh;
        }
    }
}

__device__ __forceinline__ void store_ext_limb(ExtField* dst, size_t idx, uint32_t limb, Fp val) noexcept {
    if (limb == 0U) dst[idx].c0 = val;
    else if (limb == 1U) dst[idx].c1 = val;
    else dst[idx].c2 = val;
}

// Hopper/Ampere INT8 IMMA 1-axis AuthFold for packed 3-byte signed int20/int24 weights (D in {32,64,96,128}).
// Handles exact signed [-2^23, 2^23 - 1] (including -524288) via b2_u8 = p[2]^0x80 + single bias subtraction!
// 4 warps/block (128 threads), 16 rows/warp, 0 B register spills!
template <bool Dual>
__global__ __launch_bounds__(128, 4) void auth_fold_w_packed_1axis_imma_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint32_t* __restrict__ r_list_src,
    const uint32_t* __restrict__ r_list_ret,
    size_t total_rk,
    uint32_t D,
    const uint32_t* __restrict__ eq_b,
    const ExtField* __restrict__ eq_c0_fallback,
    const ExtField* __restrict__ eq_c1_fallback,
    ExtField bias0,
    ExtField bias1,
    ExtField* __restrict__ out_rd0,
    ExtField* __restrict__ out_rd1,
    ExtField* __restrict__ out_rd1_retained) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t kNumLimbs = Dual ? 6U : 3U;
    constexpr uint32_t kNumBTiles = kNumLimbs + 1U;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t kt_cnt = D >> 5U;
    const uint32_t col_words = D >> 2U;
    const uint32_t raw_words = col_words * 3U;
    const size_t row_bytes = static_cast<size_t>(D) * 3ULL;

    __shared__ uint32_t s_B[kNumBTiles][4][8][8];
    __shared__ uint32_t s_A[4][3][16][33];
    __shared__ uint32_t s_raw[4][96];
    __shared__ Fp s_e8[4][16][kNumLimbs];

    const uint32_t b_words = kNumBTiles * kt_cnt * 64U;
    for (uint32_t i = tid; i < b_words; i += 128U) {
        const uint32_t tile = i / (kt_cnt * 64U);
        const uint32_t rem0 = i - tile * (kt_cnt * 64U);
        const uint32_t kt = rem0 >> 6U;
        const uint32_t rem1 = rem0 & 63U;
        s_B[tile][kt][rem1 >> 3U][rem1 & 7U] = eq_b[i];
    }
    __syncthreads();

    const size_t warp_id = static_cast<size_t>(blockIdx.x) * 4ULL + warp;
    const size_t row_base = warp_id * 16ULL;
    if (row_base >= total_rk) return;

    size_t src_base_row = row_base;
    size_t ret_base_row = row_base;
    if (r_list_src != nullptr || r_list_ret != nullptr) {
        const size_t blk = row_base / D;
        const uint32_t k0 = static_cast<uint32_t>(row_base - blk * D);
        if (r_list_src != nullptr) src_base_row = static_cast<size_t>(r_list_src[blk]) * D + k0;
        if (r_list_ret != nullptr) ret_base_row = static_cast<size_t>(r_list_ret[blk]) * D + k0;
    }

    // Coalesced load & 3-plane de-interleave of 16 rows x D packed 3-byte weights into s_A
    for (uint32_t row = 0U; row < 16U; ++row) {
        if (row_base + row < total_rk) {
            const uint8_t* rp = w_packed + (src_base_row + row) * row_bytes;
            if ((reinterpret_cast<uintptr_t>(rp) & 3ULL) == 0ULL) {
                const uint32_t* rp32 = reinterpret_cast<const uint32_t*>(rp);
                for (uint32_t w = lane; w < raw_words; w += 32U) {
                    s_raw[warp][w] = rp32[w];
                }
            } else {
                uint8_t* sb = reinterpret_cast<uint8_t*>(s_raw[warp]);
                for (uint32_t b = lane; b < static_cast<uint32_t>(row_bytes); b += 32U) {
                    sb[b] = rp[b];
                }
            }
            __syncwarp();
            if (lane < col_words) {
                const uint32_t u0 = s_raw[warp][lane * 3U + 0U];
                const uint32_t u1 = s_raw[warp][lane * 3U + 1U];
                const uint32_t u2 = s_raw[warp][lane * 3U + 2U];
                const uint32_t b0_lo = __byte_perm(u0, u1, 0x0630U);
                const uint32_t b1_lo = __byte_perm(u0, u1, 0x0741U);
                const uint32_t b2_lo = __byte_perm(u0, u1, 0x0052U);
                s_A[warp][0][row][lane] = __byte_perm(b0_lo, u2, 0x5210U);
                s_A[warp][1][row][lane] = __byte_perm(b1_lo, u2, 0x6210U);
                s_A[warp][2][row][lane] = __byte_perm(b2_lo, u2, 0x7410U) ^ 0x80808080U;
            }
            __syncwarp();
        } else if (lane < col_words) {
            s_A[warp][0][row][lane] = 0U;
            s_A[warp][1][row][lane] = 0U;
            s_A[warp][2][row][lane] = 0U;
        }
    }
    __syncwarp();

    // Pass 1: e8 (2^64 slice) for all kNumLimbs limbs in a single N=8 IMMA tile
    {
        int32_t d0[4] = {0, 0, 0, 0};
        int32_t d1[4] = {0, 0, 0, 0};
        int32_t d2[4] = {0, 0, 0, 0};
        for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
            const uint32_t b0 = s_B[kNumLimbs][kt][g_id][t_grp];
            const uint32_t b1 = s_B[kNumLimbs][kt][g_id][4U + t_grp];
            const uint32_t c_lo = kt * 8U + t_grp;
            const uint32_t c_hi = c_lo + 4U;
            pools_mma_m16n8k32_u8_s8(d0[0], d0[1], d0[2], d0[3],
                s_A[warp][0][g_id][c_lo], s_A[warp][0][g_id + 8U][c_lo],
                s_A[warp][0][g_id][c_hi], s_A[warp][0][g_id + 8U][c_hi], b0, b1);
            pools_mma_m16n8k32_u8_s8(d1[0], d1[1], d1[2], d1[3],
                s_A[warp][1][g_id][c_lo], s_A[warp][1][g_id + 8U][c_lo],
                s_A[warp][1][g_id][c_hi], s_A[warp][1][g_id + 8U][c_hi], b0, b1);
            pools_mma_m16n8k32_u8_s8(d2[0], d2[1], d2[2], d2[3],
                s_A[warp][2][g_id][c_lo], s_A[warp][2][g_id + 8U][c_lo],
                s_A[warp][2][g_id][c_hi], s_A[warp][2][g_id + 8U][c_hi], b0, b1);
        }
        const uint32_t col0 = t_grp * 2U;
        const uint32_t col1 = col0 + 1U;
        if (col0 < kNumLimbs) {
            const int64_t v0 = static_cast<int64_t>(d0[0]) + (static_cast<int64_t>(d1[0]) << 8) +
                               (static_cast<int64_t>(d2[0]) << 16);
            const int64_t v2 = static_cast<int64_t>(d0[2]) + (static_cast<int64_t>(d1[2]) << 8) +
                               (static_cast<int64_t>(d2[2]) << 16);
            s_e8[warp][g_id][col0] = dev_fp_from_signed(v0).mul_pow2(64U);
            s_e8[warp][g_id + 8U][col0] = dev_fp_from_signed(v2).mul_pow2(64U);
        }
        if (col1 < kNumLimbs) {
            const int64_t v1 = static_cast<int64_t>(d0[1]) + (static_cast<int64_t>(d1[1]) << 8) +
                               (static_cast<int64_t>(d2[1]) << 16);
            const int64_t v3 = static_cast<int64_t>(d0[3]) + (static_cast<int64_t>(d1[3]) << 8) +
                               (static_cast<int64_t>(d2[3]) << 16);
            s_e8[warp][g_id][col1] = dev_fp_from_signed(v1).mul_pow2(64U);
            s_e8[warp][g_id + 8U][col1] = dev_fp_from_signed(v3).mul_pow2(64U);
        }
        __syncwarp();
    }

    // Pass 2: e0..e7 for each Fp limb (kept non-unrolled for minimal register pressure & 0 B spills)
    const uint32_t sh_even = t_grp * 16U;
    const uint32_t sh_odd = sh_even + 8U;
    for (uint32_t m = 0U; m < kNumLimbs; ++m) {
        int32_t d0[4] = {0, 0, 0, 0};
        int32_t d1[4] = {0, 0, 0, 0};
        int32_t d2[4] = {0, 0, 0, 0};
        for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
            const uint32_t b0 = s_B[m][kt][g_id][t_grp];
            const uint32_t b1 = s_B[m][kt][g_id][4U + t_grp];
            const uint32_t c_lo = kt * 8U + t_grp;
            const uint32_t c_hi = c_lo + 4U;
            pools_mma_m16n8k32_u8_s8(d0[0], d0[1], d0[2], d0[3],
                s_A[warp][0][g_id][c_lo], s_A[warp][0][g_id + 8U][c_lo],
                s_A[warp][0][g_id][c_hi], s_A[warp][0][g_id + 8U][c_hi], b0, b1);
            pools_mma_m16n8k32_u8_s8(d1[0], d1[1], d1[2], d1[3],
                s_A[warp][1][g_id][c_lo], s_A[warp][1][g_id + 8U][c_lo],
                s_A[warp][1][g_id][c_hi], s_A[warp][1][g_id + 8U][c_hi], b0, b1);
            pools_mma_m16n8k32_u8_s8(d2[0], d2[1], d2[2], d2[3],
                s_A[warp][2][g_id][c_lo], s_A[warp][2][g_id + 8U][c_lo],
                s_A[warp][2][g_id][c_hi], s_A[warp][2][g_id + 8U][c_hi], b0, b1);
        }
        const int64_t r0_e = static_cast<int64_t>(d0[0]) + (static_cast<int64_t>(d1[0]) << 8) +
                             (static_cast<int64_t>(d2[0]) << 16);
        const int64_t r0_o = static_cast<int64_t>(d0[1]) + (static_cast<int64_t>(d1[1]) << 8) +
                             (static_cast<int64_t>(d2[1]) << 16);
        const int64_t r1_e = static_cast<int64_t>(d0[2]) + (static_cast<int64_t>(d1[2]) << 8) +
                             (static_cast<int64_t>(d2[2]) << 16);
        const int64_t r1_o = static_cast<int64_t>(d0[3]) + (static_cast<int64_t>(d1[3]) << 8) +
                             (static_cast<int64_t>(d2[3]) << 16);
        Fp f0 = dev_fp_from_signed(r0_e).mul_pow2(sh_even) + dev_fp_from_signed(r0_o).mul_pow2(sh_odd);
        Fp f1 = dev_fp_from_signed(r1_e).mul_pow2(sh_even) + dev_fp_from_signed(r1_o).mul_pow2(sh_odd);
        f0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f0.v, 1));
        f0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f0.v, 2));
        f1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f1.v, 1));
        f1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f1.v, 2));
        if (t_grp == 0U) {
            const bool is_mm = (Dual && m >= 3U);
            const uint32_t limb = is_mm ? (m - 3U) : m;
            const Fp bias_m = is_mm
                ? ((limb == 0U) ? bias1.c0 : ((limb == 1U) ? bias1.c1 : bias1.c2))
                : ((limb == 0U) ? bias0.c0 : ((limb == 1U) ? bias0.c1 : bias0.c2));
            f0 = f0 + s_e8[warp][g_id][m] - bias_m;
            f1 = f1 + s_e8[warp][g_id + 8U][m] - bias_m;
            if (row_base + g_id < total_rk) {
                if (!is_mm) {
                    store_ext_limb(out_rd0, row_base + g_id, limb, f0);
                } else {
                    if (out_rd1 != nullptr) store_ext_limb(out_rd1, row_base + g_id, limb, f0);
                    if (out_rd1_retained != nullptr) store_ext_limb(out_rd1_retained, ret_base_row + g_id, limb, f0);
                }
            }
            if (row_base + g_id + 8U < total_rk) {
                if (!is_mm) {
                    store_ext_limb(out_rd0, row_base + g_id + 8U, limb, f1);
                } else {
                    if (out_rd1 != nullptr) store_ext_limb(out_rd1, row_base + g_id + 8U, limb, f1);
                    if (out_rd1_retained != nullptr) store_ext_limb(out_rd1_retained, ret_base_row + g_id + 8U, limb, f1);
                }
            }
        }
    }
#else
    // Bit-exact scalar fallback for pre-Ampere architectures
    (void)eq_b;
    (void)bias0;
    (void)bias1;
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const size_t row_base = warp_id * 16ULL;
    if (row_base >= total_rk) return;
    size_t src_base_row = row_base;
    size_t ret_base_row = row_base;
    if (r_list_src != nullptr || r_list_ret != nullptr) {
        const size_t blk = row_base / D;
        const uint32_t k0 = static_cast<uint32_t>(row_base - blk * D);
        if (r_list_src != nullptr) src_base_row = static_cast<size_t>(r_list_src[blk]) * D + k0;
        if (r_list_ret != nullptr) ret_base_row = static_cast<size_t>(r_list_ret[blk]) * D + k0;
    }
    for (uint32_t row = 0U; row < 16U; ++row) {
        if (row_base + row >= total_rk) break;
        const uint8_t* p = w_packed + (src_base_row + row) * static_cast<size_t>(D) * 3ULL;
        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        for (uint32_t c = lane; c < D; c += 32U) {
            const int32_t wv = unpack_i24_3bytes(p + static_cast<size_t>(c) * 3ULL);
            if (wv != 0) {
                const Fp wf = dev_fp_from_signed(static_cast<int64_t>(wv));
                acc0 += eq_c0_fallback[c] * wf;
                if (Dual) acc1 += eq_c1_fallback[c] * wf;
            }
        }
        acc0 = warp_reduce_sum_ext(acc0);
        if (Dual) acc1 = warp_reduce_sum_ext(acc1);
        if (lane == 0U) {
            out_rd0[row_base + row] = acc0;
            if (Dual) {
                if (out_rd1 != nullptr) out_rd1[row_base + row] = acc1;
                if (out_rd1_retained != nullptr) out_rd1_retained[ret_base_row + row] = acc1;
            }
        }
    }
#endif
}

// Fast GPU scanner for verified non-zero ST_W blocks when W_packed is HBM-resident.
__global__ __launch_bounds__(256) void scan_nonzero_w_blocks_kernel(
    const uint8_t* __restrict__ d_w_packed,
    uint32_t R_cap,
    size_t block_bytes,
    uint8_t* __restrict__ flags_out) {
    const uint32_t r = blockIdx.x;
    if (r >= R_cap) return;
    __shared__ uint32_t s_nz;
    if (threadIdx.x == 0U) s_nz = 0U;
    __syncthreads();

    const uint8_t* base = d_w_packed + static_cast<size_t>(r) * block_bytes;
    uint32_t found = 0U;
    if ((reinterpret_cast<uintptr_t>(base) & 3ULL) == 0ULL && (block_bytes & 3ULL) == 0ULL) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base);
        const size_t n32 = block_bytes >> 2U;
        const size_t n32_aligned = (n32 + 31ULL) & ~31ULL;
        for (size_t i = threadIdx.x; i < n32_aligned; i += 256ULL) {
            if (i < n32 && p32[i] != 0U) {
                found = 1U;
            }
            if (__any_sync(0xFFFFFFFFU, found)) break;
        }
    } else {
        const size_t bytes_aligned = (block_bytes + 31ULL) & ~31ULL;
        for (size_t i = threadIdx.x; i < bytes_aligned; i += 256ULL) {
            if (i < block_bytes && base[i] != 0U) {
                found = 1U;
            }
            if (__any_sync(0xFFFFFFFFU, found)) break;
        }
    }
    if (found != 0U) atomicOr(&s_nz, 1U);
    __syncthreads();
    if (threadIdx.x == 0U) {
        flags_out[r] = static_cast<uint8_t>(s_nz != 0U ? 1U : 0U);
    }
}

// Hopper/Ampere INT8 IMMA 1-axis b-fold for int32 X[S_cap, T, D] -> out_sd[A_active, D] (+ optional scattered retained).
// Exact for ALL int32 values in [INT32_MIN, INT32_MAX] via 4 byte planes (b0, b1, b2, b3^0x80) + 2^31 bias!
__global__ __launch_bounds__(128, 4) void auth_fold_i32_b_imma_kernel(
    const int32_t* __restrict__ src,
    const uint32_t* __restrict__ active_ids_src,
    const uint32_t* __restrict__ active_ids_ret,
    uint32_t A_active,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ eq_b,
    const ExtField* __restrict__ eq_t_fallback,
    ExtField bias_t,
    ExtField* __restrict__ out_sd,
    ExtField* __restrict__ out_sd_retained) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t c_warps = D >> 4U;
    const size_t total_warps = static_cast<size_t>(A_active) * c_warps;
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * 4ULL + warp;
    const bool warp_active = (warp_id < total_warps);
    const size_t blk = warp_active ? (warp_id / c_warps) : 0ULL;
    const uint32_t c0 = warp_active ? static_cast<uint32_t>((warp_id - blk * c_warps) << 4U) : 0U;
    const uint32_t a_src = warp_active ? ((active_ids_src != nullptr) ? active_ids_src[blk] : static_cast<uint32_t>(blk)) : 0U;
    const uint32_t a_ret = warp_active ? ((active_ids_ret != nullptr) ? active_ids_ret[blk] : static_cast<uint32_t>(blk)) : 0U;
    const uint32_t a_dst = static_cast<uint32_t>(blk);

    __shared__ uint32_t s_B[4][4][8][8];
    __shared__ uint32_t s_A[4][4][16][33];
    __shared__ Fp s_e8[4][16][3];

    const uint32_t total_kt = T >> 5U;
    const uint32_t col_c = lane & 15U;
    const uint32_t t_half = lane >> 4U;
    const uint32_t sh_even = t_grp * 16U;
    const uint32_t sh_odd = sh_even + 8U;

    // Scalar registers (never indexed dynamically) -> guaranteed 0 B local memory stack frame!
    Fp acc0_0 = Fp::zero(), acc0_1 = Fp::zero(), acc0_2 = Fp::zero();
    Fp acc1_0 = Fp::zero(), acc1_1 = Fp::zero(), acc1_2 = Fp::zero();

    for (uint32_t t0 = 0U; t0 < T; t0 += 128U) {
        const uint32_t t_cnt = (T - t0 < 128U) ? (T - t0) : 128U;
        const uint32_t kt_cnt = t_cnt >> 5U;
        const uint32_t kt_off = t0 >> 5U;

        const uint32_t b_words = 4U * kt_cnt * 64U;
        for (uint32_t i = tid; i < b_words; i += 128U) {
            const uint32_t tile = i / (kt_cnt * 64U);
            const uint32_t rem0 = i - tile * (kt_cnt * 64U);
            const uint32_t kt = rem0 >> 6U;
            const uint32_t rem1 = rem0 & 63U;
            const size_t src_idx = (static_cast<size_t>(tile) * total_kt + kt_off + kt) * 64ULL + rem1;
            s_B[tile][kt][rem1 >> 3U][rem1 & 7U] = eq_b[src_idx];
        }
        __syncthreads();

        if (warp_active) {
            const int32_t* x_base = src + (static_cast<size_t>(a_src) * T + t0) * D + c0;
            const uint32_t tw_cnt = t_cnt >> 2U;
            for (uint32_t tw = t_half; tw < tw_cnt; tw += 2U) {
                const size_t r0_off = static_cast<size_t>(tw * 4U) * D + col_c;
                const uint32_t v0 = static_cast<uint32_t>(x_base[r0_off + 0ULL * D]);
                const uint32_t v1 = static_cast<uint32_t>(x_base[r0_off + 1ULL * D]);
                const uint32_t v2 = static_cast<uint32_t>(x_base[r0_off + 2ULL * D]);
                const uint32_t v3 = static_cast<uint32_t>(x_base[r0_off + 3ULL * D]);
                const uint32_t p01_b0 = __byte_perm(v0, v1, 0x0040U);
                const uint32_t p23_b0 = __byte_perm(v2, v3, 0x0040U);
                const uint32_t p01_b1 = __byte_perm(v0, v1, 0x0051U);
                const uint32_t p23_b1 = __byte_perm(v2, v3, 0x0051U);
                const uint32_t p01_b2 = __byte_perm(v0, v1, 0x0062U);
                const uint32_t p23_b2 = __byte_perm(v2, v3, 0x0062U);
                const uint32_t p01_b3 = __byte_perm(v0, v1, 0x0073U);
                const uint32_t p23_b3 = __byte_perm(v2, v3, 0x0073U);
                s_A[warp][0][col_c][tw] = __byte_perm(p01_b0, p23_b0, 0x5410U);
                s_A[warp][1][col_c][tw] = __byte_perm(p01_b1, p23_b1, 0x5410U);
                s_A[warp][2][col_c][tw] = __byte_perm(p01_b2, p23_b2, 0x5410U);
                s_A[warp][3][col_c][tw] = __byte_perm(p01_b3, p23_b3, 0x5410U) ^ 0x80808080U;
            }
            __syncwarp();

            // e8 pass (tile 3)
            {
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                int32_t d2[4] = {0, 0, 0, 0};
                int32_t d3[4] = {0, 0, 0, 0};
                for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
                    const uint32_t b0 = s_B[3][kt][g_id][t_grp];
                    const uint32_t b1 = s_B[3][kt][g_id][4U + t_grp];
                    const uint32_t c_lo = kt * 8U + t_grp;
                    const uint32_t c_hi = c_lo + 4U;
                    pools_mma_m16n8k32_u8_s8(d0[0], d0[1], d0[2], d0[3],
                        s_A[warp][0][g_id][c_lo], s_A[warp][0][g_id + 8U][c_lo],
                        s_A[warp][0][g_id][c_hi], s_A[warp][0][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d1[0], d1[1], d1[2], d1[3],
                        s_A[warp][1][g_id][c_lo], s_A[warp][1][g_id + 8U][c_lo],
                        s_A[warp][1][g_id][c_hi], s_A[warp][1][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d2[0], d2[1], d2[2], d2[3],
                        s_A[warp][2][g_id][c_lo], s_A[warp][2][g_id + 8U][c_lo],
                        s_A[warp][2][g_id][c_hi], s_A[warp][2][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d3[0], d3[1], d3[2], d3[3],
                        s_A[warp][3][g_id][c_lo], s_A[warp][3][g_id + 8U][c_lo],
                        s_A[warp][3][g_id][c_hi], s_A[warp][3][g_id + 8U][c_hi], b0, b1);
                }
                const uint32_t col0 = t_grp * 2U;
                const uint32_t col1 = col0 + 1U;
                if (col0 < 3U) {
                    const int64_t v0 = static_cast<int64_t>(d0[0]) + (static_cast<int64_t>(d1[0]) << 8) +
                                       (static_cast<int64_t>(d2[0]) << 16) + (static_cast<int64_t>(d3[0]) << 24);
                    const int64_t v2 = static_cast<int64_t>(d0[2]) + (static_cast<int64_t>(d1[2]) << 8) +
                                       (static_cast<int64_t>(d2[2]) << 16) + (static_cast<int64_t>(d3[2]) << 24);
                    s_e8[warp][g_id][col0] = dev_fp_from_signed(v0).mul_pow2(64U);
                    s_e8[warp][g_id + 8U][col0] = dev_fp_from_signed(v2).mul_pow2(64U);
                }
                if (col1 < 3U) {
                    const int64_t v1 = static_cast<int64_t>(d0[1]) + (static_cast<int64_t>(d1[1]) << 8) +
                                       (static_cast<int64_t>(d2[1]) << 16) + (static_cast<int64_t>(d3[1]) << 24);
                    const int64_t v3 = static_cast<int64_t>(d0[3]) + (static_cast<int64_t>(d1[3]) << 8) +
                                       (static_cast<int64_t>(d2[3]) << 16) + (static_cast<int64_t>(d3[3]) << 24);
                    s_e8[warp][g_id][col1] = dev_fp_from_signed(v1).mul_pow2(64U);
                    s_e8[warp][g_id + 8U][col1] = dev_fp_from_signed(v3).mul_pow2(64U);
                }
                __syncwarp();
            }

            // e0..e7 loop for limbs 0..2
            for (uint32_t m = 0U; m < 3U; ++m) {
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                int32_t d2[4] = {0, 0, 0, 0};
                int32_t d3[4] = {0, 0, 0, 0};
                for (uint32_t kt = 0U; kt < kt_cnt; ++kt) {
                    const uint32_t b0 = s_B[m][kt][g_id][t_grp];
                    const uint32_t b1 = s_B[m][kt][g_id][4U + t_grp];
                    const uint32_t c_lo = kt * 8U + t_grp;
                    const uint32_t c_hi = c_lo + 4U;
                    pools_mma_m16n8k32_u8_s8(d0[0], d0[1], d0[2], d0[3],
                        s_A[warp][0][g_id][c_lo], s_A[warp][0][g_id + 8U][c_lo],
                        s_A[warp][0][g_id][c_hi], s_A[warp][0][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d1[0], d1[1], d1[2], d1[3],
                        s_A[warp][1][g_id][c_lo], s_A[warp][1][g_id + 8U][c_lo],
                        s_A[warp][1][g_id][c_hi], s_A[warp][1][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d2[0], d2[1], d2[2], d2[3],
                        s_A[warp][2][g_id][c_lo], s_A[warp][2][g_id + 8U][c_lo],
                        s_A[warp][2][g_id][c_hi], s_A[warp][2][g_id + 8U][c_hi], b0, b1);
                    pools_mma_m16n8k32_u8_s8(d3[0], d3[1], d3[2], d3[3],
                        s_A[warp][3][g_id][c_lo], s_A[warp][3][g_id + 8U][c_lo],
                        s_A[warp][3][g_id][c_hi], s_A[warp][3][g_id + 8U][c_hi], b0, b1);
                }
                const int64_t r0_e = static_cast<int64_t>(d0[0]) + (static_cast<int64_t>(d1[0]) << 8) +
                                     (static_cast<int64_t>(d2[0]) << 16) + (static_cast<int64_t>(d3[0]) << 24);
                const int64_t r0_o = static_cast<int64_t>(d0[1]) + (static_cast<int64_t>(d1[1]) << 8) +
                                     (static_cast<int64_t>(d2[1]) << 16) + (static_cast<int64_t>(d3[1]) << 24);
                const int64_t r1_e = static_cast<int64_t>(d0[2]) + (static_cast<int64_t>(d1[2]) << 8) +
                                     (static_cast<int64_t>(d2[2]) << 16) + (static_cast<int64_t>(d3[2]) << 24);
                const int64_t r1_o = static_cast<int64_t>(d0[3]) + (static_cast<int64_t>(d1[3]) << 8) +
                                     (static_cast<int64_t>(d2[3]) << 16) + (static_cast<int64_t>(d3[3]) << 24);
                Fp f0 = dev_fp_from_signed(r0_e).mul_pow2(sh_even) + dev_fp_from_signed(r0_o).mul_pow2(sh_odd);
                Fp f1 = dev_fp_from_signed(r1_e).mul_pow2(sh_even) + dev_fp_from_signed(r1_o).mul_pow2(sh_odd);
                f0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f0.v, 1));
                f0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f0.v, 2));
                f1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f1.v, 1));
                f1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, f1.v, 2));
                if (t_grp == 0U) {
                    const Fp v0 = f0 + s_e8[warp][g_id][m];
                    const Fp v1 = f1 + s_e8[warp][g_id + 8U][m];
                    if (m == 0U) {
                        acc0_0 += v0;
                        acc1_0 += v1;
                    } else if (m == 1U) {
                        acc0_1 += v0;
                        acc1_1 += v1;
                    } else {
                        acc0_2 += v0;
                        acc1_2 += v1;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp_active && t_grp == 0U) {
        const ExtField v0(acc0_0 - bias_t.c0, acc0_1 - bias_t.c1, acc0_2 - bias_t.c2);
        const ExtField v1(acc1_0 - bias_t.c0, acc1_1 - bias_t.c1, acc1_2 - bias_t.c2);
        if (out_sd != nullptr) {
            out_sd[static_cast<size_t>(a_dst) * D + c0 + g_id] = v0;
            out_sd[static_cast<size_t>(a_dst) * D + c0 + g_id + 8U] = v1;
        }
        if (out_sd_retained != nullptr) {
            out_sd_retained[static_cast<size_t>(a_ret) * D + c0 + g_id] = v0;
            out_sd_retained[static_cast<size_t>(a_ret) * D + c0 + g_id + 8U] = v1;
        }
    }
#else
    (void)eq_b;
    (void)bias_t;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t c_warps = D >> 4U;
    const size_t total_warps = static_cast<size_t>(A_active) * c_warps;
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * 4ULL + warp;
    if (warp_id >= total_warps) return;
    const size_t blk = warp_id / c_warps;
    const uint32_t c0 = static_cast<uint32_t>((warp_id - blk * c_warps) << 4U);
    const uint32_t a_src = (active_ids_src != nullptr) ? active_ids_src[blk] : static_cast<uint32_t>(blk);
    const uint32_t a_ret = (active_ids_ret != nullptr) ? active_ids_ret[blk] : static_cast<uint32_t>(blk);
    const uint32_t a_dst = static_cast<uint32_t>(blk);
    if (lane < 16U) {
        const uint32_t c = c0 + lane;
        const int32_t* p = src + static_cast<size_t>(a_src) * T * D + c;
        ExtField acc = ExtField::zero();
        for (uint32_t t = 0U; t < T; ++t) {
            const int32_t v = p[static_cast<size_t>(t) * D];
            if (v != 0) acc += eq_t_fallback[t] * dev_fp_from_signed(static_cast<int64_t>(v));
        }
        if (out_sd != nullptr) out_sd[static_cast<size_t>(a_dst) * D + c] = acc;
        if (out_sd_retained != nullptr) out_sd_retained[static_cast<size_t>(a_ret) * D + c] = acc;
    }
#endif
}

// Active-ID scalar/warp AuthFold kernels for skipping idle drawers/slots/heads on GPU.
template <typename IntT>
__global__ __launch_bounds__(256) void auth_fold_int_bc_active_kernel(
    const IntT* __restrict__ src,
    const uint32_t* __restrict__ active_ids,
    uint32_t A_active,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_a) {
    const uint32_t idx_a = blockIdx.x;
    if (idx_a >= A_active) return;
    const uint32_t a = (active_ids != nullptr) ? active_ids[idx_a] : idx_a;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    const IntT* p_a = src + static_cast<size_t>(a) * static_cast<size_t>(B) * static_cast<size_t>(C);

    ExtField acc = ExtField::zero();
    if (C <= 256U && (256U % C) == 0U) {
        const uint32_t c = tid & (C - 1U);
        const uint32_t b0 = tid / C;
        const uint32_t b_step = 256U / C;
        for (uint32_t b = b0; b < B; b += b_step) {
            const int64_t v = static_cast<int64_t>(p_a[static_cast<size_t>(b) * C + c]);
            if (v != 0LL) {
                acc += eq_b[b] * dev_fp_from_signed(v);
            }
        }
        acc = acc * eq_c[c];
    } else {
        const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
        for (size_t idx = tid; idx < bc; idx += 256ULL) {
            const int64_t v = static_cast<int64_t>(p_a[idx]);
            if (v != 0LL) {
                const uint32_t b = static_cast<uint32_t>(idx / C);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * C);
                acc += (eq_b[b] * eq_c[c]) * dev_fp_from_signed(v);
            }
        }
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_a[a] = total;
    }
}

__global__ __launch_bounds__(256) void auth_fold_fp_bc_active_kernel(
    const Fp* __restrict__ src,
    const uint32_t* __restrict__ active_ids,
    uint32_t A_active,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_a) {
    const uint32_t idx_a = blockIdx.x;
    if (idx_a >= A_active) return;
    const uint32_t a = (active_ids != nullptr) ? active_ids[idx_a] : idx_a;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    const Fp* p_a = src + static_cast<size_t>(a) * static_cast<size_t>(B) * static_cast<size_t>(C);

    ExtField acc = ExtField::zero();
    if (C <= 256U && (256U % C) == 0U) {
        const uint32_t c = tid & (C - 1U);
        const uint32_t b0 = tid / C;
        const uint32_t b_step = 256U / C;
        for (uint32_t b = b0; b < B; b += b_step) {
            const Fp v = p_a[static_cast<size_t>(b) * C + c];
            if (v.v != 0ULL) {
                acc += eq_b[b] * v;
            }
        }
        acc = acc * eq_c[c];
    } else {
        const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
        for (size_t idx = tid; idx < bc; idx += 256ULL) {
            const Fp v = p_a[idx];
            if (v.v != 0ULL) {
                const uint32_t b = static_cast<uint32_t>(idx / C);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * C);
                acc += (eq_b[b] * eq_c[c]) * v;
            }
        }
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_a[a] = total;
    }
}

template <typename T>
__global__ __launch_bounds__(256) void auth_fold_dev_c_active_kernel(
    const T* __restrict__ src,
    const uint32_t* __restrict__ active_ids,
    uint32_t A_active,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_ab) {
    const size_t ab_act = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const size_t total = static_cast<size_t>(A_active) * B;
    if (ab_act >= total) return;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t idx_a = static_cast<uint32_t>(ab_act / B);
    const uint32_t b = static_cast<uint32_t>(ab_act - static_cast<size_t>(idx_a) * B);
    const uint32_t a = (active_ids != nullptr) ? active_ids[idx_a] : idx_a;
    const size_t ab = static_cast<size_t>(a) * B + b;
    const T* p = src + ab * static_cast<size_t>(C);
    ExtField acc = ExtField::zero();
    for (uint32_t c = lane; c < C; c += 32U) {
        if constexpr (std::is_same_v<T, Fp>) {
            const Fp v = p[c];
            if (v.v != 0ULL) acc += eq_c[c] * v;
        } else {
            const int64_t v = static_cast<int64_t>(p[c]);
            if (v != 0LL) acc += eq_c[c] * dev_fp_from_signed(v);
        }
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_ab[ab] = acc;
    }
}

__global__ __launch_bounds__(256) void auth_fold_fp_b_active_kernel(
    const Fp* __restrict__ src,
    const uint32_t* __restrict__ active_ids_src,
    const uint32_t* __restrict__ active_ids_ret,
    uint32_t A_active,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_ac,
    ExtField* __restrict__ out_ac_retained) {
    const size_t ac = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(A_active) * C;
    if (ac >= total) return;
    const size_t idx_a = ac / C;
    const size_t c = ac - idx_a * C;
    const uint32_t a_src = (active_ids_src != nullptr) ? active_ids_src[idx_a] : static_cast<uint32_t>(idx_a);
    const uint32_t a_ret = (active_ids_ret != nullptr) ? active_ids_ret[idx_a] : static_cast<uint32_t>(idx_a);
    const Fp* p_a = src + static_cast<size_t>(a_src) * B * C + c;
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0U; b < B; ++b) {
        const Fp v = p_a[static_cast<size_t>(b) * C];
        if (v.v != 0ULL) acc += eq_b[b] * v;
    }
    if (out_ac != nullptr) out_ac[ac] = acc;
    if (out_ac_retained != nullptr) out_ac_retained[static_cast<size_t>(a_ret) * C + c] = acc;
}

__global__ __launch_bounds__(256) void auth_fold_i32_b_active_kernel(
    const int32_t* __restrict__ src,
    const uint32_t* __restrict__ active_ids_src,
    const uint32_t* __restrict__ active_ids_ret,
    uint32_t A_active,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_ac,
    ExtField* __restrict__ out_ac_retained) {
    const size_t ac = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(A_active) * C;
    if (ac >= total) return;
    const size_t idx_a = ac / C;
    const size_t c = ac - idx_a * C;
    const uint32_t a_src = (active_ids_src != nullptr) ? active_ids_src[idx_a] : static_cast<uint32_t>(idx_a);
    const uint32_t a_ret = (active_ids_ret != nullptr) ? active_ids_ret[idx_a] : static_cast<uint32_t>(idx_a);
    const int32_t* p_a = src + static_cast<size_t>(a_src) * B * C + c;
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0U; b < B; ++b) {
        const int32_t v = p_a[static_cast<size_t>(b) * C];
        if (v != 0) acc += eq_b[b] * dev_fp_from_signed(static_cast<int64_t>(v));
    }
    if (out_ac != nullptr) out_ac[ac] = acc;
    if (out_ac_retained != nullptr) out_ac_retained[static_cast<size_t>(a_ret) * C + c] = acc;
}

__global__ __launch_bounds__(256) void gather_and_dot_mm_bars_active_kernel(
    const ExtField* __restrict__ x_bar,
    const ExtField* __restrict__ w_bar,
    const uint32_t* __restrict__ src_x,
    const uint32_t* __restrict__ wid,
    const uint32_t* __restrict__ active_mm_ids,
    uint32_t n_active,
    uint32_t D,
    ExtField* __restrict__ out_p_mm) {
    const uint32_t idx = static_cast<uint32_t>((static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U);
    if (idx >= n_active) return;
    const uint32_t i = (active_mm_ids != nullptr) ? active_mm_ids[idx] : idx;
    const uint32_t lane = threadIdx.x & 31U;
    const ExtField* xr = x_bar + static_cast<size_t>(src_x[i]) * D;
    const ExtField* wr = w_bar + static_cast<size_t>(wid[i]) * D;
    ExtField acc = ExtField::zero();
    for (uint32_t d = lane; d < D; d += 32U) {
        acc += xr[d] * wr[d];
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_p_mm[i] = acc;
    }
}

__global__ __launch_bounds__(256) void auth_fold_ext_b_active_kernel(
    const ExtField* __restrict__ src,
    const uint32_t* __restrict__ active_ids,
    uint32_t A_active,
    uint32_t B,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_a) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (idx >= static_cast<size_t>(A_active)) return;
    const uint32_t a = (active_ids != nullptr) ? active_ids[idx] : static_cast<uint32_t>(idx);
    const uint32_t lane = threadIdx.x & 31U;
    const ExtField* p = src + static_cast<size_t>(a) * B;
    ExtField acc = ExtField::zero();
    for (uint32_t b = lane; b < B; b += 32U) {
        acc += eq_b[b] * p[b];
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_a[a] = acc;
    }
}

__global__ __launch_bounds__(256) void auth_fold_w_fp_1axis_pair_active_kernel(
    const Fp* __restrict__ w_fp,
    const uint32_t* __restrict__ r_list_src,
    const uint32_t* __restrict__ r_list_ret,
    size_t total_rk,
    uint32_t D,
    const ExtField* __restrict__ eq_c0,
    const ExtField* __restrict__ eq_c1,
    ExtField* __restrict__ out_rd0,
    ExtField* __restrict__ out_rd1,
    ExtField* __restrict__ out_rd1_retained) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (warp_id >= total_rk) return;
    const uint32_t lane = threadIdx.x & 31U;
    size_t src_rk = warp_id;
    size_t ret_rk = warp_id;
    if (r_list_src != nullptr || r_list_ret != nullptr) {
        const size_t blk = warp_id / D;
        const uint32_t k = static_cast<uint32_t>(warp_id - blk * D);
        if (r_list_src != nullptr) src_rk = static_cast<size_t>(r_list_src[blk]) * D + k;
        if (r_list_ret != nullptr) ret_rk = static_cast<size_t>(r_list_ret[blk]) * D + k;
    }
    const Fp* p = w_fp + src_rk * static_cast<size_t>(D);
    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    for (uint32_t c = lane; c < D; c += 32U) {
        const Fp wf = p[c];
        if (wf.v != 0ULL) {
            acc0 += eq_c0[c] * wf;
            acc1 += eq_c1[c] * wf;
        }
    }
    acc0 = warp_reduce_sum_ext(acc0);
    acc1 = warp_reduce_sum_ext(acc1);
    if (lane == 0U) {
        out_rd0[warp_id] = acc0;
        if (out_rd1 != nullptr) out_rd1[warp_id] = acc1;
        if (out_rd1_retained != nullptr) out_rd1_retained[ret_rk] = acc1;
    }
}

__global__ __launch_bounds__(256) void auth_fold_w_packed_1axis_pair_active_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint32_t* __restrict__ r_list_src,
    const uint32_t* __restrict__ r_list_ret,
    size_t total_rk,
    uint32_t D,
    const ExtField* __restrict__ eq_c0,
    const ExtField* __restrict__ eq_c1,
    ExtField* __restrict__ out_rd0,
    ExtField* __restrict__ out_rd1,
    ExtField* __restrict__ out_rd1_retained) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (warp_id >= total_rk) return;
    const uint32_t lane = threadIdx.x & 31U;
    size_t src_rk = warp_id;
    size_t ret_rk = warp_id;
    if (r_list_src != nullptr || r_list_ret != nullptr) {
        const size_t blk = warp_id / D;
        const uint32_t k = static_cast<uint32_t>(warp_id - blk * D);
        if (r_list_src != nullptr) src_rk = static_cast<size_t>(r_list_src[blk]) * D + k;
        if (r_list_ret != nullptr) ret_rk = static_cast<size_t>(r_list_ret[blk]) * D + k;
    }
    const uint8_t* p = w_packed + src_rk * static_cast<size_t>(D) * 3ULL;
    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    for (uint32_t c = lane; c < D; c += 32U) {
        const int32_t wv = unpack_i24_3bytes(p + static_cast<size_t>(c) * 3ULL);
        if (wv != 0) {
            const Fp wf = dev_fp_from_signed(static_cast<int64_t>(wv));
            acc0 += eq_c0[c] * wf;
            acc1 += eq_c1[c] * wf;
        }
    }
    acc0 = warp_reduce_sum_ext(acc0);
    acc1 = warp_reduce_sum_ext(acc1);
    if (lane == 0U) {
        out_rd0[warp_id] = acc0;
        if (out_rd1 != nullptr) out_rd1[warp_id] = acc1;
        if (out_rd1_retained != nullptr) out_rd1_retained[ret_rk] = acc1;
    }
}

// 1 warp (32 lanes) per (r, k) row -> 8 rows per 256-thread block, coalesced across c.
__global__ __launch_bounds__(256) void auth_fold_w_packed_1axis_kernel(
    const uint8_t* __restrict__ w_packed,
    size_t total_rk,
    uint32_t D,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_rd) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (warp_id >= total_rk) return;
    const uint32_t lane = threadIdx.x & 31U;

    const uint8_t* p = w_packed + warp_id * static_cast<size_t>(D) * 3ULL;
    ExtField acc = ExtField::zero();
    for (uint32_t c = lane; c < D; c += 32U) {
        const int32_t wv = unpack_i24_3bytes(p + static_cast<size_t>(c) * 3ULL);
        if (wv != 0) {
            acc += eq_c[c] * dev_fp_from_signed(static_cast<int64_t>(wv));
        }
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_rd[warp_id] = acc;
    }
}

// Fused single-pass dual 1-axis AuthFold over W_packed: 1 warp (32 lanes) per (r, k) row.
// Reads each 3-byte weight ONCE and accumulates against both eq_c0 and eq_c1 simultaneously.
__global__ __launch_bounds__(256) void auth_fold_w_packed_1axis_pair_kernel(
    const uint8_t* __restrict__ w_packed,
    size_t total_rk,
    uint32_t D,
    const ExtField* __restrict__ eq_c0,
    const ExtField* __restrict__ eq_c1,
    ExtField* __restrict__ out_rd0,
    ExtField* __restrict__ out_rd1) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (warp_id >= total_rk) return;
    const uint32_t lane = threadIdx.x & 31U;

    const uint8_t* p = w_packed + warp_id * static_cast<size_t>(D) * 3ULL;
    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    for (uint32_t c = lane; c < D; c += 32U) {
        const int32_t wv = unpack_i24_3bytes(p + static_cast<size_t>(c) * 3ULL);
        if (wv != 0) {
            const Fp wf = dev_fp_from_signed(static_cast<int64_t>(wv));
            acc0 += eq_c0[c] * wf;
            acc1 += eq_c1[c] * wf;
        }
    }
    acc0 = warp_reduce_sum_ext(acc0);
    acc1 = warp_reduce_sum_ext(acc1);
    if (lane == 0U) {
        out_rd0[warp_id] = acc0;
        out_rd1[warp_id] = acc1;
    }
}

// Zero-H2D dual 1-axis AuthFold directly over HBM-resident Tree-0 ST_W (Fp[R_cap * D * D]):
// 1 warp (32 lanes) per (r, k) row, 100% coalesced 8-byte Fp reads.
__global__ __launch_bounds__(256) void auth_fold_w_fp_1axis_pair_kernel(
    const Fp* __restrict__ w_fp,
    size_t total_rk,
    uint32_t D,
    const ExtField* __restrict__ eq_c0,
    const ExtField* __restrict__ eq_c1,
    ExtField* __restrict__ out_rd0,
    ExtField* __restrict__ out_rd1) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (warp_id >= total_rk) return;
    const uint32_t lane = threadIdx.x & 31U;

    const Fp* p = w_fp + warp_id * static_cast<size_t>(D);
    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    for (uint32_t c = lane; c < D; c += 32U) {
        const Fp wf = p[c];
        if (wf.v != 0ULL) {
            acc0 += eq_c0[c] * wf;
            acc1 += eq_c1[c] * wf;
        }
    }
    acc0 = warp_reduce_sum_ext(acc0);
    acc1 = warp_reduce_sum_ext(acc1);
    if (lane == 0U) {
        out_rd0[warp_id] = acc0;
        out_rd1[warp_id] = acc1;
    }
}

// 1 warp (32 lanes) per matmul op i in [0..I_mm): coalesced dot(x_bar[src_x[i]], w_bar[wid[i]]).
__global__ __launch_bounds__(256) void gather_and_dot_mm_bars_kernel(
    const ExtField* __restrict__ x_bar,
    const ExtField* __restrict__ w_bar,
    const uint32_t* __restrict__ src_x,
    const uint32_t* __restrict__ wid,
    uint32_t I_mm,
    uint32_t D,
    ExtField* __restrict__ out_p_mm) {
    const uint32_t i = static_cast<uint32_t>((static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U);
    if (i >= I_mm) return;
    const uint32_t lane = threadIdx.x & 31U;

    const ExtField* xr = x_bar + static_cast<size_t>(src_x[i]) * D;
    const ExtField* wr = w_bar + static_cast<size_t>(wid[i]) * D;
    ExtField acc = ExtField::zero();
    for (uint32_t d = lane; d < D; d += 32U) {
        acc += xr[d] * wr[d];
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_p_mm[i] = acc;
    }
}

__global__ __launch_bounds__(256) void gather_mm_bar_kernel(const ExtField* __restrict__ fold,
                                                          const uint32_t* __restrict__ rows,
                                                          uint32_t D,
                                                          size_t count,
                                                          ExtField* __restrict__ out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const size_t src = static_cast<size_t>(rows[i / D]) * D + i % D;
        out[i] = fold[src];
    }
}

// 1 block (256 threads) per t -> coalesced fold over chunk [b_off, b_off + b_cnt) x c for X_logit_t_fold (exact V_tok bound!).
// accum_flag == 0 overwrites out_t[t]; accum_flag != 0 adds into out_t[t] (enables race-free 2-stream slot accumulators).
__global__ __launch_bounds__(256) void auth_fold_x_logit_t_kernel(
    const int32_t* __restrict__ x_sub_chunk,
    uint32_t b_off,
    uint32_t b_cnt,
    uint32_t T,
    uint32_t D,
    uint32_t V_tok,
    const ExtField* __restrict__ eq_bv,
    const ExtField* __restrict__ eq_lc,
    ExtField* __restrict__ out_t,
    uint32_t accum_flag) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    ExtField acc = ExtField::zero();
    if (D <= 256U && (256U % D) == 0U) {
        const uint32_t c = tid & (D - 1U);
        const uint32_t b0 = tid / D;
        const uint32_t b_step = 256U / D;
        for (uint32_t b = b0; b < b_cnt; b += b_step) {
            const uint32_t bg = b_off + b;
            if (static_cast<uint64_t>(bg) * D + c < static_cast<uint64_t>(V_tok)) {
                const int32_t v = x_sub_chunk[(static_cast<size_t>(b) * T + t) * D + c];
                if (v != 0) {
                    acc += eq_bv[bg] * dev_fp_from_signed(static_cast<int64_t>(v));
                }
            }
        }
        acc = acc * eq_lc[c];
    } else {
        const size_t bd = static_cast<size_t>(b_cnt) * static_cast<size_t>(D);
        for (size_t idx = tid; idx < bd; idx += 256ULL) {
            const uint32_t b = static_cast<uint32_t>(idx / D);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * D);
            const uint32_t bg = b_off + b;
            if (static_cast<uint64_t>(bg) * D + c < static_cast<uint64_t>(V_tok)) {
                const int32_t v = x_sub_chunk[(static_cast<size_t>(b) * T + t) * D + c];
                if (v != 0) {
                    acc += (eq_bv[bg] * eq_lc[c]) * dev_fp_from_signed(static_cast<int64_t>(v));
                }
            }
        }
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        if (accum_flag == 0U) {
            out_t[t] = total;
        } else {
            out_t[t] += total;
        }
    }
}

// Zero-H2D variant reading directly from HBM-resident Tree-1 Fp slice d_x_sub[B_V, T, D].
__global__ __launch_bounds__(256) void auth_fold_x_logit_t_dev_fp_kernel(
    const Fp* __restrict__ d_x_sub,
    uint32_t B_V,
    uint32_t T,
    uint32_t D,
    uint32_t V_tok,
    const ExtField* __restrict__ eq_bv,
    const ExtField* __restrict__ eq_lc,
    ExtField* __restrict__ out_t) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    ExtField acc = ExtField::zero();
    if (D <= 256U && (256U % D) == 0U) {
        const uint32_t c = tid & (D - 1U);
        const uint32_t b0 = tid / D;
        const uint32_t b_step = 256U / D;
        for (uint32_t b = b0; b < B_V; b += b_step) {
            if (static_cast<uint64_t>(b) * D + c < static_cast<uint64_t>(V_tok)) {
                const Fp v = d_x_sub[(static_cast<size_t>(b) * T + t) * D + c];
                if (v.v != 0ULL) {
                    acc += eq_bv[b] * v;
                }
            }
        }
        acc = acc * eq_lc[c];
    } else {
        const size_t bd = static_cast<size_t>(B_V) * static_cast<size_t>(D);
        for (size_t idx = tid; idx < bd; idx += 256ULL) {
            if (idx < static_cast<size_t>(V_tok)) {
                const uint32_t b = static_cast<uint32_t>(idx / D);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * D);
                const Fp v = d_x_sub[(static_cast<size_t>(b) * T + t) * D + c];
                if (v.v != 0ULL) {
                    acc += (eq_bv[b] * eq_lc[c]) * v;
                }
            }
        }
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_t[t] = total;
    }
}

// Single-block final reduction of num_blocks * 3 ExtField partial sums.
__global__ __launch_bounds__(256) void reduce_block_sums_ext3_kernel(
    const ExtField* __restrict__ block_in,
    uint32_t num_blocks,
    ExtField* __restrict__ out3) {
    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    for (uint32_t b = tid; b < num_blocks; b += 256U) {
        a0 += block_in[3U * b + 0U];
        a1 += block_in[3U * b + 1U];
        a2 += block_in[3U * b + 2U];
    }
    const ExtField r0 = block_reduce_sum_ext(a0, s_warp);
    __syncthreads();
    const ExtField r1 = block_reduce_sum_ext(a1, s_warp);
    __syncthreads();
    const ExtField r2 = block_reduce_sum_ext(a2, s_warp);
    if (tid == 0U) {
        out3[0] = r0;
        out3[1] = r1;
        out3[2] = r2;
    }
}

__device__ __forceinline__ ExtField dev_load_smem_loc(const uint64_t* s_loc, uint32_t slot, uint32_t tid) {
    const uint32_t base = (slot * 3U) << 8U;
    return ExtField(Fp::from_raw_unchecked(s_loc[base + (0U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_loc[base + (1U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_loc[base + (2U << 8U) + tid]));
}

__device__ __forceinline__ void dev_accum_smem_loc(uint64_t* s_loc, uint32_t slot, uint32_t tid, const ExtField& v) {
    const uint32_t base = (slot * 3U) << 8U;
    const Fp c0 = Fp::from_raw_unchecked(s_loc[base + (0U << 8U) + tid]) + v.c0;
    const Fp c1 = Fp::from_raw_unchecked(s_loc[base + (1U << 8U) + tid]) + v.c1;
    const Fp c2 = Fp::from_raw_unchecked(s_loc[base + (2U << 8U) + tid]) + v.c2;
    s_loc[base + (0U << 8U) + tid] = c0.v;
    s_loc[base + (1U << 8U) + tid] = c1.v;
    s_loc[base + (2U << 8U) + tid] = c2.v;
}

// ZC[18] Phase 1 Round 0 (int32 Q_hat & K_attn) prefix/suffix contraction kernel (0 B spills on sm_90a).
__global__ __launch_bounds__(256, 1) void attn_qk_tri_phase1_r0_eval_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t Th,
    uint32_t D,
    uint32_t half_D0,
    const int32_t* __restrict__ q_hat,
    const int32_t* __restrict__ k_attn,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    __shared__ uint64_t s_loc[3U * 3U * 256U];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (uint32_t s = 0U; s < 9U; ++s) {
        s_loc[(s << 8U) + tid] = 0ULL;
    }

    const size_t n_tasks = static_cast<size_t>(H) * half_D0;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t ti = gid; ti < n_tasks; ti += stride) {
        const uint32_t h = static_cast<uint32_t>(ti / half_D0);
        const uint32_t cp = static_cast<uint32_t>(ti - static_cast<size_t>(h) * half_D0);
        const uint32_t c0 = 2U * cp;
        const uint32_t c1 = c0 + 1U;
        const int32_t* qh_h = q_hat + static_cast<size_t>(h) * T * D;
        const int32_t* ka_h = k_attn + static_cast<size_t>(h) * T * D;

        {
            ExtField plo0 = ExtField::zero();
            ExtField plo1 = ExtField::zero();
            for (uint32_t a = 0U; a < Th; ++a) {
                {
                    const int32_t k0i = ka_h[static_cast<size_t>(a) * D + c0];
                    const int32_t k1i = ka_h[static_cast<size_t>(a) * D + c1];
                    const ExtField wb = eq_b[a];
                    if (k0i != 0) plo0 += wb * dev_fp_from_signed(static_cast<int64_t>(k0i));
                    if (k1i != 0) plo1 += wb * dev_fp_from_signed(static_cast<int64_t>(k1i));
                }
                {
                    const Fp ql0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a) * D + c0]));
                    const Fp ql1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a) * D + c1]));
                    const ExtField wha = eq_h[h] * eq_a[a];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (plo0 * ql0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (plo1 * ql1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * (((plo1 + plo1) - plo0) * ((ql1 + ql1) - ql0)));
                }
            }
        }
        {
            ExtField suf0 = ExtField::zero();
            ExtField suf1 = ExtField::zero();
            for (uint32_t b = Th; b < T; ++b) {
                const uint32_t b_rev = T - 1U - b;
                const int32_t k0i = ka_h[static_cast<size_t>(b_rev) * D + c0];
                const int32_t k1i = ka_h[static_cast<size_t>(b_rev) * D + c1];
                const ExtField wb = eq_b[b];
                if (k0i != 0) suf0 += wb * dev_fp_from_signed(static_cast<int64_t>(k0i));
                if (k1i != 0) suf1 += wb * dev_fp_from_signed(static_cast<int64_t>(k1i));
            }
            for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                const uint32_t a = static_cast<uint32_t>(a_s);
                const uint32_t a_rev = T - 1U - a;
                {
                    const Fp qh0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a_rev) * D + c0]));
                    const Fp qh1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a_rev) * D + c1]));
                    const ExtField wha = eq_h[h] * eq_a[a];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (suf0 * qh0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (suf1 * qh1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * (((suf1 + suf1) - suf0) * ((qh1 + qh1) - qh0)));
                }
                if (a > 0U) {
                    const int32_t k0i = ka_h[static_cast<size_t>(a_rev) * D + c0];
                    const int32_t k1i = ka_h[static_cast<size_t>(a_rev) * D + c1];
                    const ExtField wb = eq_b[a];
                    if (k0i != 0) suf0 += wb * dev_fp_from_signed(static_cast<int64_t>(k0i));
                    if (k1i != 0) suf1 += wb * dev_fp_from_signed(static_cast<int64_t>(k1i));
                }
            }
        }
    }

    const ExtField r0 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 0U, tid), s_warp);
    __syncthreads();
    const ExtField r1 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 1U, tid), s_warp);
    __syncthreads();
    const ExtField r2 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 2U, tid), s_warp);
    if (tid == 0U) {
        block_out[3U * blockIdx.x + 0U] = r0;
        block_out[3U * blockIdx.x + 1U] = r1;
        block_out[3U * blockIdx.x + 2U] = r2;
    }
}

// Warp-parallel ZC[18] Phase 1 Round 0: 1 warp (32 lanes) per (h, cp), parallelizing across Th = T/2
// via warp-shuffle inclusive/exclusive scans so small H * half_D0 still saturates all H100 SMs (0 B spills on sm_90a).
__global__ __launch_bounds__(256) void attn_qk_tri_phase1_r0_eval_warp_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t Th,
    uint32_t D,
    uint32_t half_D0,
    const int32_t* __restrict__ q_hat,
    const int32_t* __restrict__ k_attn,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    __shared__ uint64_t s_loc[3U * 3U * 256U];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (uint32_t s = 0U; s < 9U; ++s) {
        s_loc[(s << 8U) + tid] = 0ULL;
    }

    const size_t n_tasks = static_cast<size_t>(H) * half_D0;
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + tid) >> 5U;
    const size_t total_warps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5U;
    const uint32_t lane = tid & 31U;

    for (size_t ti = warp_id; ti < n_tasks; ti += total_warps) {
        const uint32_t h = static_cast<uint32_t>(ti / half_D0);
        const uint32_t cp = static_cast<uint32_t>(ti - static_cast<size_t>(h) * half_D0);
        const uint32_t c0 = 2U * cp;
        const uint32_t c1 = c0 + 1U;
        const int32_t* qh_h = q_hat + static_cast<size_t>(h) * T * D;
        const int32_t* ka_h = k_attn + static_cast<size_t>(h) * T * D;

        // Lower half: a in [0, Th), plo(a) = sum_{j=0..a} eq_b[j] * K(h, j)
        {
            ExtField carry0 = ExtField::zero();
            ExtField carry1 = ExtField::zero();
            for (uint32_t t0 = 0U; t0 < Th; t0 += 32U) {
                const uint32_t a = t0 + lane;
                ExtField plo0 = ExtField::zero();
                {
                    ExtField v0 = ExtField::zero();
                    if (a < Th) {
                        const int32_t k0i = ka_h[static_cast<size_t>(a) * D + c0];
                        if (k0i != 0) v0 = eq_b[a] * dev_fp_from_signed(static_cast<int64_t>(k0i));
                    }
                    plo0 = carry0 + warp_inclusive_scan_ext(v0, lane);
                    carry0 = warp_broadcast_ext(plo0, 31);
                }
                ExtField plo1 = ExtField::zero();
                {
                    ExtField v1 = ExtField::zero();
                    if (a < Th) {
                        const int32_t k1i = ka_h[static_cast<size_t>(a) * D + c1];
                        if (k1i != 0) v1 = eq_b[a] * dev_fp_from_signed(static_cast<int64_t>(k1i));
                    }
                    plo1 = carry1 + warp_inclusive_scan_ext(v1, lane);
                    carry1 = warp_broadcast_ext(plo1, 31);
                }
                if (a < Th) {
                    const Fp ql0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a) * D + c0]));
                    const Fp ql1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a) * D + c1]));
                    const ExtField wha = eq_h[h] * eq_a[a];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (plo0 * ql0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (plo1 * ql1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * (((plo1 + plo1) - plo0) * ((ql1 + ql1) - ql0)));
                }
            }
        }
        // Upper half: a = Th-1..0 (i = 0..Th-1), suf(a) = sum_{b=a+1..T-1} eq_b[b] * K(h, T-1-b)
        {
            ExtField base0 = ExtField::zero();
            ExtField base1 = ExtField::zero();
            for (uint32_t b = Th + lane; b < T; b += 32U) {
                const uint32_t b_rev = T - 1U - b;
                const ExtField wb = eq_b[b];
                const int32_t k0i = ka_h[static_cast<size_t>(b_rev) * D + c0];
                const int32_t k1i = ka_h[static_cast<size_t>(b_rev) * D + c1];
                if (k0i != 0) base0 += wb * dev_fp_from_signed(static_cast<int64_t>(k0i));
                if (k1i != 0) base1 += wb * dev_fp_from_signed(static_cast<int64_t>(k1i));
            }
            ExtField carry0 = warp_broadcast_ext(warp_reduce_sum_ext(base0), 0);
            ExtField carry1 = warp_broadcast_ext(warp_reduce_sum_ext(base1), 0);
            for (uint32_t i0 = 0U; i0 < Th; i0 += 32U) {
                const uint32_t i = i0 + lane;
                const uint32_t a = (i < Th) ? (Th - 1U - i) : 0U;
                const uint32_t a_rev = (i < Th) ? (T - 1U - a) : 0U;
                ExtField suf0 = ExtField::zero();
                {
                    ExtField u0 = ExtField::zero();
                    if (i < Th) {
                        const int32_t k0i = ka_h[static_cast<size_t>(a_rev) * D + c0];
                        if (k0i != 0) u0 = eq_b[a] * dev_fp_from_signed(static_cast<int64_t>(k0i));
                    }
                    const ExtField s0 = warp_inclusive_scan_ext(u0, lane);
                    suf0 = carry0 + (s0 - u0);
                    carry0 += warp_broadcast_ext(s0, 31);
                }
                ExtField suf1 = ExtField::zero();
                {
                    ExtField u1 = ExtField::zero();
                    if (i < Th) {
                        const int32_t k1i = ka_h[static_cast<size_t>(a_rev) * D + c1];
                        if (k1i != 0) u1 = eq_b[a] * dev_fp_from_signed(static_cast<int64_t>(k1i));
                    }
                    const ExtField s1 = warp_inclusive_scan_ext(u1, lane);
                    suf1 = carry1 + (s1 - u1);
                    carry1 += warp_broadcast_ext(s1, 31);
                }
                if (i < Th) {
                    const Fp qh0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a_rev) * D + c0]));
                    const Fp qh1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[static_cast<size_t>(a_rev) * D + c1]));
                    const ExtField wha = eq_h[h] * eq_a[a];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (suf0 * qh0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (suf1 * qh1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * (((suf1 + suf1) - suf0) * ((qh1 + qh1) - qh0)));
                }
            }
        }
    }

    const ExtField r0 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 0U, tid), s_warp);
    __syncthreads();
    const ExtField r1 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 1U, tid), s_warp);
    __syncthreads();
    const ExtField r2 = block_reduce_sum_ext(dev_load_smem_loc(s_loc, 2U, tid), s_warp);
    if (tid == 0U) {
        block_out[3U * blockIdx.x + 0U] = r0;
        block_out[3U * blockIdx.x + 1U] = r1;
        block_out[3U * blockIdx.x + 2U] = r2;
    }
}

__global__ __launch_bounds__(256) void attn_qk_tri_phase1_r0_fold_q_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t Th,
    uint32_t D,
    uint32_t half_D0,
    ExtField g0,
    const int32_t* __restrict__ q_hat,
    ExtField* __restrict__ qlo_out,
    ExtField* __restrict__ qhi_out) {
    const size_t total = static_cast<size_t>(H) * Th * half_D0;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < total; idx += stride) {
        const uint32_t cp = static_cast<uint32_t>(idx % half_D0);
        const size_t ha = idx / half_D0;
        const uint32_t a = static_cast<uint32_t>(ha % Th);
        const uint32_t h = static_cast<uint32_t>(ha / Th);
        const int32_t* qh_h = q_hat + static_cast<size_t>(h) * T * D;
        const size_t off_lo = static_cast<size_t>(a) * D + 2U * cp;
        const size_t off_hi = static_cast<size_t>(T - 1U - a) * D + 2U * cp;
        const Fp l0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[off_lo]));
        const Fp l1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[off_lo + 1ULL]));
        qlo_out[idx] = ExtField(l0) + g0 * (l1 - l0);
        const Fp h0 = dev_fp_from_signed(static_cast<int64_t>(qh_h[off_hi]));
        const Fp h1 = dev_fp_from_signed(static_cast<int64_t>(qh_h[off_hi + 1ULL]));
        qhi_out[idx] = ExtField(h0) + g0 * (h1 - h0);
    }
}

__global__ __launch_bounds__(256) void attn_qk_tri_phase1_r0_fold_k_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t D,
    uint32_t half_D0,
    ExtField g0,
    const int32_t* __restrict__ k_attn,
    ExtField* __restrict__ kcur_out,
    ExtField* __restrict__ krev_out) {
    const size_t total = static_cast<size_t>(H) * T * half_D0;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < total; idx += stride) {
        const uint32_t cp = static_cast<uint32_t>(idx % half_D0);
        const size_t hb = idx / half_D0;
        const uint32_t b = static_cast<uint32_t>(hb % T);
        const uint32_t h = static_cast<uint32_t>(hb / T);
        const size_t src_off = (static_cast<size_t>(h) * T + b) * D + 2U * cp;
        const Fp v0 = dev_fp_from_signed(static_cast<int64_t>(k_attn[src_off]));
        const Fp v1 = dev_fp_from_signed(static_cast<int64_t>(k_attn[src_off + 1ULL]));
        const ExtField folded = ExtField(v0) + g0 * (v1 - v0);
        kcur_out[idx] = folded;
        const size_t rev_idx = (static_cast<size_t>(h) * T + (T - 1U - b)) * half_D0 + cp;
        krev_out[rev_idx] = folded;
    }
}

// ZC[18] Phase 1 Rounds r >= 1 (ExtField Qlo, Qhi, K_cur, Krev) contraction kernel.
__global__ __launch_bounds__(256, 1) void attn_qk_tri_phase1_ext_eval_kernel(
    size_t n_tasks,
    uint32_t T,
    uint32_t Th,
    uint32_t cur_D,
    uint32_t log2_next_D,
    const ExtField* __restrict__ qlo,
    const ExtField* __restrict__ qhi,
    const ExtField* __restrict__ k_cur,
    const ExtField* __restrict__ krev,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    // Keep the thread's three running sums outside the prefix/suffix register live ranges.
    __shared__ uint64_t s_loc[3U * 3U * 256U];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (uint32_t s = 0U; s < 9U; ++s) s_loc[(s << 8U) + tid] = 0ULL;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t ti = gid; ti < n_tasks; ti += stride) {
        const uint32_t h = static_cast<uint32_t>(ti >> log2_next_D);
        const size_t col = 2U * (ti & ((cur_D >> 1U) - 1U));
        const size_t q_base = static_cast<size_t>(h) * Th * cur_D + col;
        const size_t k_base = static_cast<size_t>(h) * T * cur_D + col;

        ExtField a0 = ExtField::zero();
        ExtField a1 = ExtField::zero();
        ExtField a2 = ExtField::zero();

        {
            ExtField plo0 = ExtField::zero();
            ExtField plo1 = ExtField::zero();
            for (uint32_t a = 0U; a < Th; ++a) {
                const ExtField wb = eq_b[a];
                plo0 += wb * k_cur[k_base + static_cast<size_t>(a) * cur_D];
                plo1 += wb * k_cur[k_base + static_cast<size_t>(a) * cur_D + 1U];
                const ExtField ql0 = qlo[q_base + static_cast<size_t>(a) * cur_D];
                const ExtField ql1 = qlo[q_base + static_cast<size_t>(a) * cur_D + 1U];
                const ExtField ql2 = ql1 + (ql1 - ql0);
                const ExtField plo2 = plo1 + (plo1 - plo0);
                const ExtField wa = eq_a[a];
                a0 += wa * (plo0 * ql0);
                a1 += wa * (plo1 * ql1);
                a2 += wa * (plo2 * ql2);
            }
        }
        {
            ExtField suf0 = ExtField::zero();
            ExtField suf1 = ExtField::zero();
            for (uint32_t b = Th; b < T; ++b) {
                const ExtField wb = eq_b[b];
                suf0 += wb * krev[k_base + static_cast<size_t>(b) * cur_D];
                suf1 += wb * krev[k_base + static_cast<size_t>(b) * cur_D + 1U];
            }
            for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                const uint32_t a = static_cast<uint32_t>(a_s);
                const ExtField qh0 = qhi[q_base + static_cast<size_t>(a) * cur_D];
                const ExtField qh1 = qhi[q_base + static_cast<size_t>(a) * cur_D + 1U];
                const ExtField qh2 = qh1 + (qh1 - qh0);
                const ExtField suf2 = suf1 + (suf1 - suf0);
                const ExtField wa = eq_a[a];
                a0 += wa * (suf0 * qh0);
                a1 += wa * (suf1 * qh1);
                a2 += wa * (suf2 * qh2);
                if (a > 0U) {
                    const ExtField wb = eq_b[a];
                    suf0 += wb * krev[k_base + static_cast<size_t>(a) * cur_D];
                    suf1 += wb * krev[k_base + static_cast<size_t>(a) * cur_D + 1U];
                }
            }
        }
        const ExtField wh = eq_h[h];
        dev_accum_smem_loc(s_loc, 0U, tid, wh * a0);
        dev_accum_smem_loc(s_loc, 1U, tid, wh * a1);
        dev_accum_smem_loc(s_loc, 2U, tid, wh * a2);
    }

#pragma unroll
    for (uint32_t x = 0; x < 3U; ++x) {
        const ExtField sum = block_reduce_sum_ext(dev_load_smem_loc(s_loc, x, tid), s_warp);
        if (tid == 0U) block_out[3U * blockIdx.x + x] = sum;
        __syncthreads();
    }
}

// Warp-parallel ZC[18] Phase 1 Rounds r >= 1: 1 warp (32 lanes) per (h, cp), parallelizing across Th = T/2
// so later rounds (small H * next_D) can use more SMs.
__global__ __launch_bounds__(256, 1) void attn_qk_tri_phase1_ext_eval_warp_kernel(
    size_t n_tasks,
    uint32_t T,
    uint32_t Th,
    uint32_t cur_D,
    uint32_t log2_next_D,
    const ExtField* __restrict__ qlo,
    const ExtField* __restrict__ qhi,
    const ExtField* __restrict__ k_cur,
    const ExtField* __restrict__ krev,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    __shared__ uint64_t s_loc[3U * 3U * 256U];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (uint32_t s = 0U; s < 9U; ++s) s_loc[(s << 8U) + tid] = 0ULL;
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const size_t total_warps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5U;
    const uint32_t lane = threadIdx.x & 31U;

    for (size_t ti = warp_id; ti < n_tasks; ti += total_warps) {
        const uint32_t h = static_cast<uint32_t>(ti >> log2_next_D);
        const size_t col = 2U * (ti & ((cur_D >> 1U) - 1U));
        const size_t q_base = static_cast<size_t>(h) * Th * cur_D + col;
        const size_t k_base = static_cast<size_t>(h) * T * cur_D + col;

        // Lower half: inclusive scan along a = 0..Th-1
        {
            ExtField carry0 = ExtField::zero();
            ExtField carry1 = ExtField::zero();
            for (uint32_t t0 = 0U; t0 < Th; t0 += 32U) {
                const uint32_t a = t0 + lane;
                ExtField plo0 = ExtField::zero();
                {
                    ExtField v0 = ExtField::zero();
                    if (a < Th) {
                        v0 = eq_b[a] * k_cur[k_base + static_cast<size_t>(a) * cur_D];
                    }
                    plo0 = carry0 + warp_inclusive_scan_ext(v0, lane);
                    carry0 = warp_broadcast_ext(plo0, 31);
                }
                ExtField plo1 = ExtField::zero();
                {
                    ExtField v1 = ExtField::zero();
                    if (a < Th) {
                        v1 = eq_b[a] * k_cur[k_base + static_cast<size_t>(a) * cur_D + 1U];
                    }
                    plo1 = carry1 + warp_inclusive_scan_ext(v1, lane);
                    carry1 = warp_broadcast_ext(plo1, 31);
                }
                if (a < Th) {
                    const ExtField wha = eq_h[h] * eq_a[a];
                    const ExtField ql0 = qlo[q_base + static_cast<size_t>(a) * cur_D];
                    const ExtField ql1 = qlo[q_base + static_cast<size_t>(a) * cur_D + 1U];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (plo0 * ql0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (plo1 * ql1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * ((plo1 + (plo1 - plo0)) * (ql1 + (ql1 - ql0))));
                }
            }
        }
        // Upper half: base sum over [Th, T) + exclusive suffix scan along a = Th-1..0
        {
            ExtField base0 = ExtField::zero();
            ExtField base1 = ExtField::zero();
            for (uint32_t b = Th + lane; b < T; b += 32U) {
                const ExtField wb = eq_b[b];
                base0 += wb * krev[k_base + static_cast<size_t>(b) * cur_D];
                base1 += wb * krev[k_base + static_cast<size_t>(b) * cur_D + 1U];
            }
            ExtField carry0 = warp_broadcast_ext(warp_reduce_sum_ext(base0), 0);
            ExtField carry1 = warp_broadcast_ext(warp_reduce_sum_ext(base1), 0);
            for (uint32_t i0 = 0U; i0 < Th; i0 += 32U) {
                const uint32_t i = i0 + lane;
                const uint32_t a = (i < Th) ? (Th - 1U - i) : 0U;
                ExtField suf0 = ExtField::zero();
                {
                    ExtField u0 = ExtField::zero();
                    if (i < Th) {
                        u0 = eq_b[a] * krev[k_base + static_cast<size_t>(a) * cur_D];
                    }
                    const ExtField s0 = warp_inclusive_scan_ext(u0, lane);
                    suf0 = carry0 + (s0 - u0);
                    carry0 += warp_broadcast_ext(s0, 31);
                }
                ExtField suf1 = ExtField::zero();
                {
                    ExtField u1 = ExtField::zero();
                    if (i < Th) {
                        u1 = eq_b[a] * krev[k_base + static_cast<size_t>(a) * cur_D + 1U];
                    }
                    const ExtField s1 = warp_inclusive_scan_ext(u1, lane);
                    suf1 = carry1 + (s1 - u1);
                    carry1 += warp_broadcast_ext(s1, 31);
                }
                if (i < Th) {
                    const ExtField wha = eq_h[h] * eq_a[a];
                    const ExtField qh0 = qhi[q_base + static_cast<size_t>(a) * cur_D];
                    const ExtField qh1 = qhi[q_base + static_cast<size_t>(a) * cur_D + 1U];
                    dev_accum_smem_loc(s_loc, 0U, tid, wha * (suf0 * qh0));
                    dev_accum_smem_loc(s_loc, 1U, tid, wha * (suf1 * qh1));
                    dev_accum_smem_loc(s_loc, 2U, tid, wha * ((suf1 + (suf1 - suf0)) * (qh1 + (qh1 - qh0))));
                }
            }
        }
    }

#pragma unroll
    for (uint32_t x = 0; x < 3U; ++x) {
        const ExtField sum = block_reduce_sum_ext(dev_load_smem_loc(s_loc, x, tid), s_warp);
        if (tid == 0U) block_out[3U * blockIdx.x + x] = sum;
        __syncthreads();
    }
}

// Fused 4-array round fold for ZC[18] Phase 1 (k_out_n == 2 * q_out_n).
__global__ __launch_bounds__(256) void attn_qk_tri_phase1_ext_fold4_kernel(
    size_t q_out_n,
    size_t k_out_n,
    ExtField gr,
    const ExtField* __restrict__ src_qlo,
    ExtField* __restrict__ dst_qlo,
    const ExtField* __restrict__ src_qhi,
    ExtField* __restrict__ dst_qhi,
    const ExtField* __restrict__ src_kcur,
    ExtField* __restrict__ dst_kcur,
    const ExtField* __restrict__ src_krev,
    ExtField* __restrict__ dst_krev) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < k_out_n; i += stride) {
        const size_t j = 2ULL * i;
        {
            const ExtField kc0 = src_kcur[j];
            dst_kcur[i] = kc0 + gr * (src_kcur[j + 1ULL] - kc0);
        }
        {
            const ExtField kr0 = src_krev[j];
            dst_krev[i] = kr0 + gr * (src_krev[j + 1ULL] - kr0);
        }
        if (i < q_out_n) {
            const ExtField ql0 = src_qlo[j];
            dst_qlo[i] = ql0 + gr * (src_qlo[j + 1ULL] - ql0);
            const ExtField qh0 = src_qhi[j];
            dst_qhi[i] = qh0 + gr * (src_qhi[j + 1ULL] - qh0);
        }
    }
}

__global__ __launch_bounds__(256) void attn_qk_seed_summary_kernel(
    size_t count, uint32_t Th, const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ q, ExtField* __restrict__ sums, ExtField* __restrict__ diag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const ExtField value = eq_a[i % Th] * q[i];
        sums[i] = value;
        diag[i] = value;
    }
}

// For each head, form the lower suffix or upper prefix terms for both halves of b.
template <bool Lower>
__global__ __launch_bounds__(256) void attn_qk_b_scan_kernel(
    uint32_t H, uint32_t n_blk, const ExtField* __restrict__ sums,
    const ExtField* __restrict__ diag, ExtField* __restrict__ out) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    const size_t row = static_cast<size_t>(h) * n_blk;
    ExtField* dst = out + 2ULL * row;
    ExtField running = ExtField::zero();
    for (uint32_t i = 0; i < n_blk; ++i) {
        const uint32_t a = Lower ? n_blk - 1U - i : i;
        if constexpr (Lower) {
            dst[a] = running + diag[row + a];
            running += sums[row + a];
        } else {
            running += sums[row + a];
            dst[a] = running - diag[row + a];
        }
    }
    for (uint32_t b = n_blk; b < 2U * n_blk; ++b) {
        dst[b] = Lower ? ExtField::zero() : running;
    }
}

template <bool APhase>
__global__ __launch_bounds__(256) void attn_qk_contract_term_kernel(
    size_t pairs, uint32_t cols, const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_col, const ExtField* __restrict__ a,
    const ExtField* __restrict__ values, const ExtField* __restrict__ key,
    bool complement_a, ExtField* __restrict__ blocks) {
    __shared__ ExtField s_warp[8];
    const uint32_t half = cols >> 1U;
    const Fp point = Fp::from_raw_unchecked(blockIdx.y);
    ExtField acc = ExtField::zero();
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t h = i / half;
        const size_t col = 2ULL * (i % half);
        const size_t pos = h * cols + col;
        const size_t a_pos = APhase ? col : pos;
        ExtField term = a[a_pos] + (a[a_pos + 1ULL] - a[a_pos]) * point;
        if constexpr (APhase) {
            if (complement_a) term = ExtField::one() - term;
        }
        term *= values[pos] + (values[pos + 1ULL] - values[pos]) * point;
        term *= eq_col[col] + (eq_col[col + 1ULL] - eq_col[col]) * point;
        term *= eq_h[h];
        if constexpr (APhase) term *= key[h];
        acc += term;
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (threadIdx.x == 0U) blocks[blockIdx.y * gridDim.x + blockIdx.x] = total;
}

__global__ __launch_bounds__(256) void attn_qk_reduce_terms_kernel(
    uint32_t blocks, const ExtField* __restrict__ lo, const ExtField* __restrict__ hi,
    ExtField* __restrict__ out) {
    __shared__ ExtField s_warp[8];
    const size_t off = static_cast<size_t>(blockIdx.x) * blocks;
    ExtField acc = ExtField::zero();
    for (uint32_t i = threadIdx.x; i < blocks; i += blockDim.x) {
        acc += lo[off + i] + hi[off + i];
    }
    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (threadIdx.x == 0U) out[blockIdx.x] = total;
}

__global__ __launch_bounds__(256) void attn_qk_fold_summary_kernel(
    size_t count, ExtField gamma, const ExtField* __restrict__ sums, const ExtField* __restrict__ diag,
    ExtField* __restrict__ next_sums, ExtField* __restrict__ next_diag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const size_t j = 2ULL * i;
        const ExtField s1 = sums[j + 1ULL];
        next_sums[i] = sums[j] + s1;
        const ExtField d0 = diag[j] + s1;
        next_diag[i] = d0 + gamma * (diag[j + 1ULL] - d0);
    }
}

// 1 block (256 threads) per r -> coalesced across c, only 1 ExtField*ExtField per thread!
__global__ __launch_bounds__(256) void auth_fold_w_packed_2axis_kernel(
    const uint8_t* __restrict__ w_packed,
    uint32_t R_chunk,
    uint32_t D,
    const ExtField* __restrict__ eq_k,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_r) {
    const uint32_t r = blockIdx.x;
    if (r >= R_chunk) return;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    const uint8_t* w_r =
        w_packed + static_cast<size_t>(r) * static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;

    ExtField acc = ExtField::zero();
    if (D <= 256U && (256U % D) == 0U) {
        const uint32_t c = tid & (D - 1U);
        const uint32_t k0 = tid / D;
        const uint32_t k_step = 256U / D;
        for (uint32_t k = k0; k < D; k += k_step) {
            const uint8_t* p = w_r + (static_cast<size_t>(k) * D + c) * 3ULL;
            const int32_t wv = unpack_i24_3bytes(p);
            if (wv != 0) {
                acc += eq_k[k] * dev_fp_from_signed(static_cast<int64_t>(wv));
            }
        }
        acc = acc * eq_c[c];
    } else {
        const size_t dd = static_cast<size_t>(D) * static_cast<size_t>(D);
        for (size_t idx = tid; idx < dd; idx += 256ULL) {
            const uint32_t k = static_cast<uint32_t>(idx / D);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(k) * D);
            const int32_t wv = unpack_i24_3bytes(w_r + idx * 3ULL);
            if (wv != 0) {
                acc += (eq_k[k] * eq_c[c]) * dev_fp_from_signed(static_cast<int64_t>(wv));
            }
        }
    }

    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_r[r] = total;
    }
}

// 1 block (256 threads) per a -> 100% coalesced reads across c, full H100 SM occupancy even for small A!
template <typename IntT>
__global__ __launch_bounds__(256) void auth_fold_int_bc_kernel(
    const IntT* __restrict__ src,
    uint32_t A_chunk,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_a) {
    const uint32_t a = blockIdx.x;
    if (a >= A_chunk) return;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    const IntT* p_a = src + static_cast<size_t>(a) * static_cast<size_t>(B) * static_cast<size_t>(C);

    ExtField acc = ExtField::zero();
    if (C <= 256U && (256U % C) == 0U) {
        const uint32_t c = tid & (C - 1U);
        const uint32_t b0 = tid / C;
        const uint32_t b_step = 256U / C;
        for (uint32_t b = b0; b < B; b += b_step) {
            const int64_t v = static_cast<int64_t>(p_a[static_cast<size_t>(b) * C + c]);
            if (v != 0LL) {
                acc += eq_b[b] * dev_fp_from_signed(v);
            }
        }
        acc = acc * eq_c[c];
    } else {
        const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
        for (size_t idx = tid; idx < bc; idx += 256ULL) {
            const int64_t v = static_cast<int64_t>(p_a[idx]);
            if (v != 0LL) {
                const uint32_t b = static_cast<uint32_t>(idx / C);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * C);
                acc += (eq_b[b] * eq_c[c]) * dev_fp_from_signed(v);
            }
        }
    }

    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_a[a] = total;
    }
}

__global__ __launch_bounds__(256) void auth_fold_fp_bc_kernel(
    const Fp* __restrict__ src,
    uint32_t A,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_a) {
    const uint32_t a = blockIdx.x;
    if (a >= A) return;

    __shared__ ExtField s_warp[8];
    const uint32_t tid = threadIdx.x;
    const Fp* p_a = src + static_cast<size_t>(a) * static_cast<size_t>(B) * static_cast<size_t>(C);

    ExtField acc = ExtField::zero();
    if (C <= 256U && (256U % C) == 0U) {
        const uint32_t c = tid & (C - 1U);
        const uint32_t b0 = tid / C;
        const uint32_t b_step = 256U / C;
        for (uint32_t b = b0; b < B; b += b_step) {
            const Fp v = p_a[static_cast<size_t>(b) * C + c];
            if (v.v != 0ULL) {
                acc += eq_b[b] * v;
            }
        }
        acc = acc * eq_c[c];
    } else {
        const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
        for (size_t idx = tid; idx < bc; idx += 256ULL) {
            const Fp v = p_a[idx];
            if (v.v != 0ULL) {
                const uint32_t b = static_cast<uint32_t>(idx / C);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(b) * C);
                acc += (eq_b[b] * eq_c[c]) * v;
            }
        }
    }

    const ExtField total = block_reduce_sum_ext(acc, s_warp);
    if (tid == 0U) {
        out_a[a] = total;
    }
}

__global__ __launch_bounds__(256) void auth_fold_fp_b_kernel(
    const Fp* __restrict__ src,
    uint32_t A_chunk,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_ac) {
    const size_t ac = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(A_chunk) * static_cast<size_t>(C);
    if (ac >= total) return;

    const size_t a = ac / static_cast<size_t>(C);
    const size_t c = ac - a * static_cast<size_t>(C);
    const Fp* p_a = src + a * static_cast<size_t>(B) * static_cast<size_t>(C) + c;
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0; b < B; ++b) {
        const Fp v = p_a[static_cast<size_t>(b) * static_cast<size_t>(C)];
        if (v.v != 0ULL) {
            acc += eq_b[b] * v;
        }
    }
    out_ac[ac] = acc;
}

__global__ __launch_bounds__(256) void auth_fold_i32_b_kernel(
    const int32_t* __restrict__ src,
    uint32_t A_chunk,
    uint32_t B,
    uint32_t C,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_ac) {
    const size_t ac = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(A_chunk) * static_cast<size_t>(C);
    if (ac >= total) return;

    const size_t a = ac / static_cast<size_t>(C);
    const size_t c = ac - a * static_cast<size_t>(C);
    const int32_t* p_a = src + a * static_cast<size_t>(B) * static_cast<size_t>(C) + c;
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0; b < B; ++b) {
        const int32_t v = p_a[static_cast<size_t>(b) * static_cast<size_t>(C)];
        if (v != 0) {
            acc += eq_b[b] * dev_fp_from_signed(static_cast<int64_t>(v));
        }
    }
    out_ac[ac] = acc;
}

// 1 warp (32 lanes) per ab row -> coalesced across c.
template <typename IntT>
__global__ __launch_bounds__(256) void auth_fold_int_c_kernel(
    const IntT* __restrict__ src,
    size_t AB_chunk,
    uint32_t C,
    const ExtField* __restrict__ eq_c,
    ExtField* __restrict__ out_ab) {
    const size_t ab = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (ab >= AB_chunk) return;
    const uint32_t lane = threadIdx.x & 31U;

    const IntT* p = src + ab * static_cast<size_t>(C);
    ExtField acc = ExtField::zero();
    for (uint32_t c = lane; c < C; c += 32U) {
        const int64_t v = static_cast<int64_t>(p[c]);
        if (v != 0LL) {
            acc += eq_c[c] * dev_fp_from_signed(v);
        }
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_ab[ab] = acc;
    }
}

// 1 warp (32 lanes) per a row -> coalesced across b.
__global__ __launch_bounds__(256) void auth_fold_ext_b_kernel(
    const ExtField* __restrict__ src,
    uint32_t A_chunk,
    uint32_t B,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ out_a) {
    const size_t a = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    if (a >= static_cast<size_t>(A_chunk)) return;
    const uint32_t lane = threadIdx.x & 31U;

    const ExtField* p = src + a * static_cast<size_t>(B);
    ExtField acc = ExtField::zero();
    for (uint32_t b = lane; b < B; b += 32U) {
        acc += eq_b[b] * p[b];
    }
    acc = warp_reduce_sum_ext(acc);
    if (lane == 0U) {
        out_a[a] = acc;
    }
}

// ============================================================================
// 2. Tree 1 Primary Conversions & Limb Decomposition Kernels (0 B Spills)
// ============================================================================

__global__ __launch_bounds__(256) void convert_i32_to_fp_kernel(
    const int32_t* __restrict__ src, size_t n, Fp* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dev_fp_from_signed(static_cast<int64_t>(src[i]));
}

__global__ __launch_bounds__(256) void convert_i64_to_fp_kernel(
    const int64_t* __restrict__ src, size_t n, Fp* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dev_fp_from_signed(src[i]);
}

__global__ __launch_bounds__(256) void convert_u32_to_fp_kernel(
    const uint32_t* __restrict__ src, size_t n, Fp* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Fp::from_raw_unchecked(src[i]);
}

__global__ __launch_bounds__(256) void convert_u64_to_fp_kernel(
    const uint64_t* __restrict__ src, size_t n, Fp* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Fp(src[i]);
}

__global__ __launch_bounds__(256) void sat_round_shift12_witness_kernel(
    const int64_t* __restrict__ acc_in,
    size_t n,
    Fp* __restrict__ acc_fp_opt,
    Fp* __restrict__ y_lo,
    Fp* __restrict__ y_hi,
    Fp* __restrict__ r_out,
    Fp* __restrict__ s_out,
    Fp* __restrict__ d0,
    Fp* __restrict__ d1,
    Fp* __restrict__ d2) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t acc = acc_in[i];
    if (acc_fp_opt != nullptr) {
        acc_fp_opt[i] = dev_fp_from_signed(acc);
    }
    Fp lo, hi, r, s, v0, v1, v2;
    dev_sat_round_shift12_elem(acc, lo, hi, r, s, v0, v1, v2);
    y_lo[i] = lo;
    y_hi[i] = hi;
    r_out[i] = r;
    s_out[i] = s;
    d0[i] = v0;
    d1[i] = v1;
    d2[i] = v2;
}

__global__ __launch_bounds__(256) void clamp_int24_witness_kernel(
    const int64_t* __restrict__ z_in,
    size_t n,
    Fp* __restrict__ y_lo,
    Fp* __restrict__ y_hi,
    Fp* __restrict__ s_out,
    Fp* __restrict__ d0,
    Fp* __restrict__ d1) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp lo, hi, s, v0, v1;
    dev_clamp_int24_elem(z_in[i], lo, hi, s, v0, v1);
    y_lo[i] = lo;
    y_hi[i] = hi;
    s_out[i] = s;
    d0[i] = v0;
    d1[i] = v1;
}

struct NormSlot3DevOut {
    Fp* nm_ylo; Fp* nm_yhi; Fp* nm_r; Fp* nm_s; Fp* nm_d0; Fp* nm_d1; Fp* nm_d2;
    Fp* yn_ylo; Fp* yn_yhi; Fp* yn_r; Fp* yn_s; Fp* yn_d0; Fp* yn_d1;
};

__global__ __launch_bounds__(256) void norm_slot3_witness_kernel(
    size_t n,
    uint32_t log2_D,
    uint32_t log2_T,
    const int32_t* __restrict__ u_eff,
    const uint64_t* __restrict__ r_slot,
    const int32_t* __restrict__ n_mid,
    const int32_t* __restrict__ gamma,
    NormSlot3DevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const size_t c = i & ((size_t(1) << log2_D) - 1ULL);
    const size_t ut = i >> log2_D;
    const size_t u_loc = ut >> log2_T;

    const int64_t acc_nm = static_cast<int64_t>(u_eff[i]) * static_cast<int64_t>(r_slot[ut]);
    int64_t nm_val = 0LL;
    {
        Fp lo, hi, r, s, v0, v1, v2;
        dev_sat_round_shift12_elem(acc_nm, lo, hi, r, s, v0, v1, v2);
        out.nm_ylo[i] = lo;
        out.nm_yhi[i] = hi;
        out.nm_r[i] = r;
        out.nm_s[i] = s;
        out.nm_d0[i] = v0;
        out.nm_d1[i] = v1;
        out.nm_d2[i] = v2;
        nm_val = (n_mid != nullptr)
                     ? static_cast<int64_t>(n_mid[i])
                     : (static_cast<int64_t>(lo.v + (hi.v << 16U)) - (INT24_MAX + 1LL));
    }

    const int64_t acc_yn = nm_val * static_cast<int64_t>(gamma[(u_loc << log2_D) + c]);
    {
        Fp lo, hi, r, s, v0, v1, d2_dum;
        dev_sat_round_shift12_elem(acc_yn, lo, hi, r, s, v0, v1, d2_dum);
        if (!d2_dum.is_zero()) {
            atomicOr(err_flag, 1U);
        }
        out.yn_ylo[i] = lo;
        out.yn_yhi[i] = hi;
        out.yn_r[i] = r;
        out.yn_s[i] = s;
        out.yn_d0[i] = v0;
        out.yn_d1[i] = v1;
    }
}

__global__ __launch_bounds__(256) void rope_y_split_witness_kernel(
    const int32_t* __restrict__ y_rope,
    size_t n,
    Fp* __restrict__ yr_lo,
    Fp* __restrict__ yr_hi) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t y_u24 = static_cast<uint64_t>(static_cast<int64_t>(y_rope[i]) + INT24_MAX + 1LL);
    yr_lo[i] = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    yr_hi[i] = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
}

struct RopeHalfDevIn {
    const int32_t* u_rope;
    const uint32_t* rope_amp;
    const uint32_t* q_rot;
    const uint32_t* phi_rot;
    const uint32_t* lo_rot;
    const int32_t* c_raw;
    const int32_t* s_raw;
    const int32_t* c_rot;
    const int32_t* s_rot;
};

struct RopeHalfDevOut {
    Fp* qrot_lo; Fp* qrot_hi; Fp* phi; Fp* lo;
    Fp* cr_lo; Fp* cr_hi; Fp* sr_lo; Fp* sr_hi;
    Fp* r_crot; Fp* r_srot;
    Fp* ye_s; Fp* ye_d0; Fp* ye_d1; Fp* r_ye;
    Fp* yo_s; Fp* yo_d0; Fp* yo_d1; Fp* r_yo;
    Fp* cos_idx; Fp* cos_val; Fp* sin_idx; Fp* sin_val;
};

__global__ __launch_bounds__(256) void rope_half_witness_kernel(
    size_t n_half,
    uint32_t log2_TDh,
    RopeHalfDevIn in,
    RopeHalfDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t ih = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ih >= n_half) return;

    const size_t u_loc = ih >> log2_TDh;
    const int64_t amp = static_cast<int64_t>(in.rope_amp[u_loc]);

    const uint32_t qr = in.q_rot[ih];
    const uint32_t pr = in.phi_rot[ih];
    const uint32_t lr = in.lo_rot[ih];
    if (qr >= (1U << 24) || pr >= T_U16_SIZE || lr >= T_U16_SIZE) atomicOr(err_flag, 1U);
    out.qrot_lo[ih] = Fp::from_raw_unchecked(qr & 0xFFFFULL);
    out.qrot_hi[ih] = Fp::from_raw_unchecked((qr >> 16) & 0xFFULL);
    out.phi[ih] = Fp::from_raw_unchecked(pr);
    out.lo[ih] = Fp::from_raw_unchecked(lr);
    if (out.cos_idx != nullptr) out.cos_idx[ih] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_COS_OFFSET) + pr);
    if (out.sin_idx != nullptr) out.sin_idx[ih] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_SIN_OFFSET) + pr);

    int64_t cr = 0LL;
    {
        const int32_t craw = in.c_raw[ih];
        if (out.cos_val != nullptr) out.cos_val[ih] = dev_fp_from_signed(static_cast<int64_t>(craw));
        const int64_t acc_c = static_cast<int64_t>(craw) * amp + Q12_HALF;
        cr = acc_c >> Q12_SHIFT;
        const uint64_t rc = static_cast<uint64_t>(acc_c - (cr << Q12_SHIFT));
        if (cr != static_cast<int64_t>(in.c_rot[ih]) || cr < -65536LL || cr > 65535LL) {
            atomicOr(err_flag, 2U);
        }
        const uint64_t cr_sh = static_cast<uint64_t>(cr + 65536LL);
        out.cr_lo[ih] = Fp::from_raw_unchecked(cr_sh & 0xFFFFULL);
        out.cr_hi[ih] = Fp::from_raw_unchecked((cr_sh >> 16) & 1ULL);
        out.r_crot[ih] = Fp::from_raw_unchecked(rc);
    }

    int64_t sr = 0LL;
    {
        const int32_t sraw = in.s_raw[ih];
        if (out.sin_val != nullptr) out.sin_val[ih] = dev_fp_from_signed(static_cast<int64_t>(sraw));
        const int64_t acc_s = static_cast<int64_t>(sraw) * amp + Q12_HALF;
        sr = acc_s >> Q12_SHIFT;
        const uint64_t rs = static_cast<uint64_t>(acc_s - (sr << Q12_SHIFT));
        if (sr != static_cast<int64_t>(in.s_rot[ih]) || sr < -65536LL || sr > 65535LL) {
            atomicOr(err_flag, 4U);
        }
        const uint64_t sr_sh = static_cast<uint64_t>(sr + 65536LL);
        out.sr_lo[ih] = Fp::from_raw_unchecked(sr_sh & 0xFFFFULL);
        out.sr_hi[ih] = Fp::from_raw_unchecked((sr_sh >> 16) & 1ULL);
        out.r_srot[ih] = Fp::from_raw_unchecked(rs);
    }

    const int64_t ue = static_cast<int64_t>(in.u_rope[2ULL * ih]);
    const int64_t uo = static_cast<int64_t>(in.u_rope[2ULL * ih + 1ULL]);
    {
        Fp dlo, dhi, rr, ss, d0, d1, d2;
        dev_sat_round_shift12_elem(ue * cr - uo * sr, dlo, dhi, rr, ss, d0, d1, d2);
        if (!d2.is_zero()) atomicOr(err_flag, 8U);
        out.r_ye[ih] = rr;
        out.ye_s[ih] = ss;
        out.ye_d0[ih] = d0;
        out.ye_d1[ih] = d1;
    }
    {
        Fp dlo, dhi, rr, ss, d0, d1, d2;
        dev_sat_round_shift12_elem(ue * sr + uo * cr, dlo, dhi, rr, ss, d0, d1, d2);
        if (!d2.is_zero()) atomicOr(err_flag, 16U);
        out.r_yo[ih] = rr;
        out.yo_s[ih] = ss;
        out.yo_d0[ih] = d0;
        out.yo_d1[ih] = d1;
    }
}

struct SwigluDevOut {
    Fp* u_gate_fp; Fp* v_up_fp;
    Fp* x_lo; Fp* x_hi; Fp* s_neg; Fp* s_pos; Fp* sd0; Fp* sd1;
    Fp* f_idx; Fp* f_val;
    Fp* y_lo; Fp* y_hi; Fp* r_p; Fp* y_s; Fp* d0; Fp* d1; Fp* d2;
};

__global__ __launch_bounds__(256) void swiglu_witness_kernel(
    size_t n,
    const int32_t* __restrict__ u_gate,
    const int32_t* __restrict__ v_up,
    const int32_t* __restrict__ s_silu,
    const int32_t* __restrict__ t_fn_silu,
    SwigluDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int32_t g = u_gate[i];
    const int32_t vu = v_up[i];
    out.u_gate_fp[i] = dev_fp_from_signed(static_cast<int64_t>(g));
    out.v_up_fp[i] = dev_fp_from_signed(static_cast<int64_t>(vu));

    uint32_t xi = 0U;
    uint32_t sn = 0U;
    uint32_t sp = 0U;
    uint64_t ds = 0ULL;
    if (g < -65536) {
        sn = 1U;
        xi = 0U;
        ds = static_cast<uint64_t>(-65537LL - static_cast<int64_t>(g));
    } else if (g > 65535) {
        sp = 1U;
        xi = 131071U;
        ds = static_cast<uint64_t>(static_cast<int64_t>(g) - 65536LL);
    } else {
        xi = static_cast<uint32_t>(g + 65536);
    }
    out.x_lo[i] = Fp::from_raw_unchecked(xi & 0xFFFFU);
    out.x_hi[i] = Fp::from_raw_unchecked((xi >> 16) & 1U);
    out.s_neg[i] = Fp::from_raw_unchecked(sn);
    out.s_pos[i] = Fp::from_raw_unchecked(sp);
    out.sd0[i] = Fp::from_raw_unchecked(ds & 0xFFFFULL);
    out.sd1[i] = Fp::from_raw_unchecked((ds >> 16) & 0xFFFFULL);
    if (out.f_idx != nullptr) out.f_idx[i] = Fp::from_raw_unchecked(xi);
    if (out.f_val != nullptr) out.f_val[i] = dev_fp_from_signed(static_cast<int64_t>(t_fn_silu[xi]));

    const int64_t prod = static_cast<int64_t>(s_silu[i]) * static_cast<int64_t>(vu);
    Fp ylo, yhi, rp, ys, d0, d1, d2;
    dev_sat_round_shift12_elem(prod, ylo, yhi, rp, ys, d0, d1, d2);
    if (d2.v >= 256ULL) atomicOr(err_flag, 1U);
    out.y_lo[i] = ylo;
    out.y_hi[i] = yhi;
    out.r_p[i] = rp;
    out.y_s[i] = ys;
    out.d0[i] = d0;
    out.d1[i] = d1;
    out.d2[i] = d2;
}

struct AttnFeat3DevOut {
    Fp* qh_ylo; Fp* qh_yhi; Fp* qh_r; Fp* qh_s; Fp* qh_d0; Fp* qh_d1;
    Fp* oa_ylo; Fp* oa_yhi;
    Fp* ra0; Fp* ra1; Fp* ra2; Fp* rg0; Fp* rg1; Fp* rg2;
};

__global__ __launch_bounds__(256) void attn_feat3_witness_kernel(
    size_t n,
    uint32_t log2_D,
    uint32_t log2_T,
    const int32_t* __restrict__ q_attn,
    const uint32_t* __restrict__ q_scale,
    const int32_t* __restrict__ o_attn,
    const uint64_t* __restrict__ rem_attn,
    const int64_t* __restrict__ z_attn,
    AttnFeat3DevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const size_t ht = i >> log2_D;
    const size_t h_loc = ht >> log2_T;
    const int64_t qsc = static_cast<int64_t>(q_scale[h_loc]);

    {
        Fp ylo, yhi, qr, qs, d0, d1, d2_dum;
        dev_sat_round_shift12_elem(static_cast<int64_t>(q_attn[i]) * qsc,
                                   ylo, yhi, qr, qs, d0, d1, d2_dum);
        if (!d2_dum.is_zero()) atomicOr(err_flag, 1U);
        out.qh_ylo[i] = ylo;
        out.qh_yhi[i] = yhi;
        out.qh_r[i] = qr;
        out.qh_s[i] = qs;
        out.qh_d0[i] = d0;
        out.qh_d1[i] = d1;
    }

    {
        const uint64_t o_u24 =
            static_cast<uint64_t>(static_cast<int64_t>(o_attn[i]) + INT24_MAX + 1LL);
        out.oa_ylo[i] = Fp::from_raw_unchecked(o_u24 & 0xFFFFULL);
        out.oa_yhi[i] = Fp::from_raw_unchecked((o_u24 >> 16) & 0xFFULL);
    }

    {
        const uint64_t two_z = static_cast<uint64_t>(2LL * z_attn[ht]);
        const uint64_t rem = rem_attn[i];
        if (two_z < 1ULL || rem >= two_z || (two_z >> 32) >= 256ULL) {
            atomicOr(err_flag, 2U);
        }
        const uint64_t rg = two_z - 1ULL - rem;
        out.ra0[i] = Fp::from_raw_unchecked(rem & 0xFFFFULL);
        out.ra1[i] = Fp::from_raw_unchecked((rem >> 16) & 0xFFFFULL);
        out.ra2[i] = Fp::from_raw_unchecked((rem >> 32) & 0xFFULL);
        out.rg0[i] = Fp::from_raw_unchecked(rg & 0xFFFFULL);
        out.rg1[i] = Fp::from_raw_unchecked((rg >> 16) & 0xFFFFULL);
        out.rg2[i] = Fp::from_raw_unchecked((rg >> 32) & 0xFFULL);
    }
}

struct AttnTriDevIn {
    const uint32_t* m_win; const uint32_t* d_in; const uint32_t* d_out;
    const uint32_t* b_big; const uint32_t* u_idx; const uint32_t* raw_exp;
    const uint32_t* e_attn;
    const int64_t* s_qk; const int64_t* u_diff; const int64_t* r_qk; const int64_t* d_big;
};

struct AttnTriDevOut {
    Fp* m_win; Fp* s_qk; Fp* u_diff; Fp* b_big; Fp* e_tri;
    Fp* din0; Fp* din1; Fp* dout0; Fp* dout1;
    Fp* sqk0; Fp* sqk1; Fp* sqk2; Fp* r_qk;
    Fp* u_idx; Fp* exp_idx; Fp* exp_val;
    Fp* db0; Fp* db1; Fp* db2;
};

__global__ __launch_bounds__(256) void attn_tri_fold_witness_kernel(
    size_t n_tri,
    uint32_t T,
    uint32_t log2_T,
    uint32_t log2_Th,
    AttnTriDevIn in,
    AttnTriDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t dst_ab = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (dst_ab >= n_tri) return;

    const uint32_t b = static_cast<uint32_t>(dst_ab & (static_cast<size_t>(T) - 1ULL));
    const size_t ha = dst_ab >> log2_T;
    const uint32_t a = static_cast<uint32_t>(ha & ((size_t(1) << log2_Th) - 1ULL));
    const size_t h_loc = ha >> log2_Th;

    const bool is_le = (b <= a);
    const uint32_t t_orig = is_le ? a : (T - 1U - a);
    const uint32_t j_orig = is_le ? b : (T - 1U - b);
    const size_t src_ij = (((h_loc << log2_T) + t_orig) << log2_T) + j_orig;

    out.m_win[dst_ab] = Fp::from_raw_unchecked(in.m_win[src_ij]);
    out.b_big[dst_ab] = Fp::from_raw_unchecked(in.b_big[src_ij]);
    out.e_tri[dst_ab] = Fp::from_raw_unchecked(in.e_attn[src_ij]);
    out.u_diff[dst_ab] = dev_fp_from_signed(in.u_diff[src_ij]);

    {
        const uint32_t di = in.d_in[src_ij];
        const uint32_t do_ = in.d_out[src_ij];
        if (di >= (1U << 24) || do_ >= (1U << 24)) atomicOr(err_flag, 1U);
        out.din0[dst_ab] = Fp::from_raw_unchecked(di & 0xFFFFU);
        out.din1[dst_ab] = Fp::from_raw_unchecked((di >> 16) & 0xFFU);
        out.dout0[dst_ab] = Fp::from_raw_unchecked(do_ & 0xFFFFU);
        out.dout1[dst_ab] = Fp::from_raw_unchecked((do_ >> 16) & 0xFFU);
    }

    {
        const int64_t sqk_v = in.s_qk[src_ij];
        out.s_qk[dst_ab] = dev_fp_from_signed(sqk_v);
        const int64_t sqk_sh_i = sqk_v + (1LL << 47);
        if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
            atomicOr(err_flag, 2U);
        }
        const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
        out.sqk0[dst_ab] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
        out.sqk1[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
        out.sqk2[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);
    }

    {
        const int64_t rqk_v = in.r_qk[src_ij];
        if (rqk_v < 0LL || rqk_v >= 4096LL) atomicOr(err_flag, 4U);
        out.r_qk[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
    }

    {
        const uint32_t ui = in.u_idx[src_ij];
        if (ui >= T_U16_SIZE) atomicOr(err_flag, 4U);
        out.u_idx[dst_ab] = Fp::from_raw_unchecked(ui);
        if (out.exp_idx != nullptr) {
            out.exp_idx[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_EXP18_OFFSET) + ui);
        }
        if (out.exp_val != nullptr) {
            out.exp_val[dst_ab] = Fp::from_raw_unchecked(in.raw_exp[src_ij]);
        }
    }

    {
        const int64_t dbg_i = in.d_big[src_ij];
        if (dbg_i < 0LL || static_cast<uint64_t>(dbg_i) >= (1ULL << 48)) {
            atomicOr(err_flag, 8U);
        }
        const uint64_t dbg = static_cast<uint64_t>(dbg_i);
        out.db0[dst_ab] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
        out.db1[dst_ab] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
        out.db2[dst_ab] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
    }
}

struct AttnDiagDevOut {
    Fp* sqk_d; Fp* bbig_d; Fp* e_diag;
    Fp* sqkd0; Fp* sqkd1; Fp* sqkd2; Fp* r_qkd;
    Fp* uidx_d; Fp* expd_idx; Fp* expd_val;
    Fp* dbd0; Fp* dbd1; Fp* dbd2;
};

__global__ __launch_bounds__(256) void attn_diag_witness_kernel(
    size_t n_diag,
    uint32_t Th,
    uint32_t log2_T,
    uint32_t log2_Th,
    const int64_t* __restrict__ s_qk,
    const uint32_t* __restrict__ b_big,
    const uint32_t* __restrict__ e_attn,
    const int64_t* __restrict__ r_qk,
    const uint32_t* __restrict__ u_idx,
    const uint32_t* __restrict__ raw_exp,
    const int64_t* __restrict__ d_big,
    AttnDiagDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t dst_d = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (dst_d >= n_diag) return;

    const uint32_t a = static_cast<uint32_t>(dst_d & (static_cast<size_t>(Th) - 1ULL));
    const size_t h_loc = dst_d >> log2_Th;
    const uint32_t t_orig = Th + a;
    const size_t src_ij = (((h_loc << log2_T) + t_orig) << log2_T) + t_orig;

    const int64_t sqk_v = s_qk[src_ij];
    out.sqk_d[dst_d] = dev_fp_from_signed(sqk_v);
    out.bbig_d[dst_d] = Fp::from_raw_unchecked(b_big[src_ij]);
    out.e_diag[dst_d] = Fp::from_raw_unchecked(e_attn[src_ij]);

    const int64_t sqk_sh_i = sqk_v + (1LL << 47);
    if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
        atomicOr(err_flag, 1U);
    }
    const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
    out.sqkd0[dst_d] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
    out.sqkd1[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
    out.sqkd2[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);

    const int64_t rqk_v = r_qk[src_ij];
    const uint32_t ui = u_idx[src_ij];
    if (rqk_v < 0LL || rqk_v >= 4096LL || ui >= T_U16_SIZE) atomicOr(err_flag, 2U);
    out.r_qkd[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
    out.uidx_d[dst_d] = Fp::from_raw_unchecked(ui);
    if (out.expd_idx != nullptr) {
        out.expd_idx[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_EXP18_OFFSET) + ui);
    }
    if (out.expd_val != nullptr) {
        out.expd_val[dst_d] = Fp::from_raw_unchecked(raw_exp[src_ij]);
    }

    const uint64_t dbg = static_cast<uint64_t>(d_big[src_ij]);
    out.dbd0[dst_d] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
    out.dbd1[dst_d] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
    out.dbd2[dst_d] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
}

__global__ __launch_bounds__(256) void attn_peak_route_witness_kernel(
    size_t n_rows,
    uint32_t T,
    uint32_t Th,
    uint32_t log2_T,
    uint32_t log2_Th,
    const uint32_t* __restrict__ j_peak,
    Fp* __restrict__ bpk_tri,
    Fp* __restrict__ apk_out,
    Fp* __restrict__ bpk_out,
    Fp* __restrict__ dpk0,
    Fp* __restrict__ dpk1,
    unsigned long long* __restrict__ m_attn_peak_u64,
    uint32_t* __restrict__ err_flag) {
    const size_t ht = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ht >= n_rows) return;

    const uint32_t t = static_cast<uint32_t>(ht & (static_cast<size_t>(T) - 1ULL));
    const size_t h_loc = ht >> log2_T;
    const uint32_t jp = j_peak[ht];
    const uint32_t b_t_hi = (t >= Th) ? 1U : 0U;
    const uint32_t b_tri = (b_t_hi == 1U && jp == t) ? 0U : 1U;
    bpk_tri[ht] = Fp::from_raw_unchecked(b_tri);

    const bool valid = jp < T && t >= jp + b_t_hi;
    if (b_tri != 0U && !valid) atomicOr(err_flag, 1U);
    const uint32_t count = b_tri * static_cast<uint32_t>(valid);
    const uint32_t a = b_t_hi == 0U ? t : T - 1U - t;
    const uint32_t b = b_t_hi == 0U ? jp : T - 1U - jp;
    const uint32_t d = (t - jp - b_t_hi) * count;
    apk_out[ht] = Fp::from_raw_unchecked(a * count);
    bpk_out[ht] = Fp::from_raw_unchecked(b * count);
    dpk0[ht] = Fp::from_raw_unchecked(d & 0xFFFFU);
    dpk1[ht] = Fp::from_raw_unchecked((d >> 16) & 0xFFU);
    // Give a diagonal peak a public, in-bounds destination for its zero count.
    const size_t dst_ab = (((h_loc << log2_Th) + a) << log2_T) + (count != 0U ? b : t);
    atomicAdd(&m_attn_peak_u64[dst_ab], static_cast<unsigned long long>(count));
}

struct Tree1LinearOut {
    Fp *acc, *res, *q_lo, *q_hi, *q_r, *q_s, *q_d0, *q_d1, *q_d2;
    Fp *y_lo, *y_hi, *y_s, *y_d0, *y_d1;
};

template <bool Derive>
__global__ __launch_bounds__(256, 2) void tree1_linear_kernel(
    size_t n, uint32_t log2_TD, uint32_t D, const int64_t* acc, const int32_t* res,
    const int64_t* z_lin, const int32_t* bias, const uint32_t* res_en, Tree1LinearOut out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t a = acc[i];
    const int64_t rv = res[i];
    out.acc[i] = dev_fp_from_signed(a);
    out.res[i] = dev_fp_from_signed(rv);
    Fp lo, hi, r, s, d0, d1, d2;
    dev_sat_round_shift12_elem(a, lo, hi, r, s, d0, d1, d2);
    out.q_lo[i] = lo;
    out.q_hi[i] = hi;
    out.q_r[i] = r;
    out.q_s[i] = s;
    out.q_d0[i] = d0;
    out.q_d1[i] = d1;
    out.q_d2[i] = d2;
    int64_t z;
    if constexpr (Derive) {
        const size_t u = i >> log2_TD;
        const int64_t q = static_cast<int64_t>(lo.v + (hi.v << 16U)) - (INT24_MAX + 1LL);
        z = q + static_cast<int64_t>(bias[u * D + (i & (D - 1U))]) + res_en[u] * rv;
    } else {
        z = z_lin[i];
    }
    dev_clamp_int24_elem(z, lo, hi, s, d0, d1);
    out.y_lo[i] = lo;
    out.y_hi[i] = hi;
    out.y_s[i] = s;
    out.y_d0[i] = d0;
    out.y_d1[i] = d1;
}

__global__ __launch_bounds__(256, 2) void tree1_linear_dev_x_kernel(
    size_t n, size_t tdc_base, uint32_t log2_TD, uint32_t D, const int64_t* __restrict__ acc,
    const int32_t* __restrict__ d_x_slab, const uint32_t* __restrict__ src_res,
    const int32_t* __restrict__ bias, const uint32_t* __restrict__ res_en, Tree1LinearOut out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t gi = tdc_base + i;
    const size_t u = gi >> log2_TD;
    const size_t td = size_t{1} << log2_TD;
    const size_t tdc = gi & (td - 1ULL);
    const int64_t a = acc[i];
    const int64_t rv = static_cast<int64_t>(d_x_slab[static_cast<size_t>(src_res[u]) * td + tdc]);
    out.acc[i] = dev_fp_from_signed(a);
    out.res[i] = dev_fp_from_signed(rv);
    Fp lo, hi, r, s, d0, d1, d2;
    dev_sat_round_shift12_elem(a, lo, hi, r, s, d0, d1, d2);
    out.q_lo[i] = lo;
    out.q_hi[i] = hi;
    out.q_r[i] = r;
    out.q_s[i] = s;
    out.q_d0[i] = d0;
    out.q_d1[i] = d1;
    out.q_d2[i] = d2;
    const int64_t q = static_cast<int64_t>(lo.v + (hi.v << 16U)) - (INT24_MAX + 1LL);
    const int64_t z = q + static_cast<int64_t>(bias[u * D + (gi & (D - 1U))]) + res_en[u] * rv;
    dev_clamp_int24_elem(z, lo, hi, s, d0, d1);
    out.y_lo[i] = lo;
    out.y_hi[i] = hi;
    out.y_s[i] = s;
    out.y_d0[i] = d0;
    out.y_d1[i] = d1;
}

__global__ __launch_bounds__(256) void tree1_fill_u16_kernel(uint16_t* __restrict__ dst, size_t n, uint16_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ __launch_bounds__(256) void tree1_fill_u32_kernel(uint32_t* __restrict__ dst, size_t n, uint32_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ __launch_bounds__(256) void tree1_fill_fp_kernel(Fp* __restrict__ dst, size_t n, Fp val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ __launch_bounds__(256) void tree1_scatter_inc_u32_kernel(
    uint32_t* __restrict__ dst, const uint32_t* __restrict__ indices, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(dst + indices[i], 1U);
    }
}

// HBM-native gather of T1_U_NORM and T1_U_EFF directly from resident T1_X (0 H2D!).
__global__ __launch_bounds__(256) void tree1_gather_norm_from_x_kernel(
    size_t n, uint32_t log2_TD, uint32_t log2_D,
    const int32_t* __restrict__ d_x_slab,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ valid_norm_col,
    int32_t* __restrict__ d_u_norm,
    int32_t* __restrict__ d_u_eff) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t u = i >> log2_TD;
    const size_t tdc = i & ((size_t{1} << log2_TD) - 1ULL);
    const size_t c = i & ((size_t{1} << log2_D) - 1ULL);
    const int32_t v = d_x_slab[(static_cast<size_t>(src_norm[u]) << log2_TD) + tdc];
    if (d_u_norm != nullptr) d_u_norm[i] = v;
    if (d_u_eff != nullptr) d_u_eff[i] = (valid_norm_col[(u << log2_D) + c] != 0U) ? v : 0;
}

// HBM-native gather of T1_K_ATTN and T1_V_ATTN directly from resident T1_X (0 H2D!).
__global__ __launch_bounds__(256) void tree1_gather_kv_from_x_kernel(
    size_t n, uint32_t log2_TD,
    const int32_t* __restrict__ d_x_slab,
    const uint32_t* __restrict__ src_k,
    const uint32_t* __restrict__ src_v,
    int32_t* __restrict__ d_k_attn,
    int32_t* __restrict__ d_v_attn) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t h = i >> log2_TD;
    const size_t tdc = i & ((size_t{1} << log2_TD) - 1ULL);
    if (d_k_attn != nullptr) d_k_attn[i] = d_x_slab[(static_cast<size_t>(src_k[h]) << log2_TD) + tdc];
    if (d_v_attn != nullptr) d_v_attn[i] = d_x_slab[(static_cast<size_t>(src_v[h]) << log2_TD) + tdc];
}

// Fused HBM-native RoPE witness + planes kernel reading U_rope directly from T1_X & LUTs (-1.48 GB H2D!).
__global__ __launch_bounds__(256) void tree1_rope_dev_x_kernel(
    size_t n_half, size_t tm_base, size_t planes_stride, uint32_t log2_TD, uint32_t log2_Dh,
    const int32_t* __restrict__ d_x_slab,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ omega,
    const int32_t* __restrict__ t_fn_cos,
    const int32_t* __restrict__ t_fn_sin,
    Fp* __restrict__ u_rope_fp,
    Fp* __restrict__ yr_lo,
    Fp* __restrict__ yr_hi,
    RopeHalfDevOut out,
    Fp* __restrict__ planes_dst,
    uint32_t* __restrict__ err_flag) {
    const size_t ih = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ih >= n_half) return;

    const uint32_t log2_TDh = log2_TD - 1U;
    const size_t gih = tm_base + ih;
    const size_t u_loc = gih >> log2_TDh;
    const size_t tm = gih & ((size_t{1} << log2_TDh) - 1ULL);
    const size_t t = tm >> log2_Dh;
    const size_t m = tm & ((size_t{1} << log2_Dh) - 1ULL);

    const size_t x_off = (static_cast<size_t>(src_rope[u_loc]) << log2_TD) + (tm << 1U);
    const int64_t ue = static_cast<int64_t>(d_x_slab[x_off]);
    const int64_t uo = static_cast<int64_t>(d_x_slab[x_off + 1ULL]);
    const Fp ue_fp = dev_fp_from_signed(ue);
    const Fp uo_fp = dev_fp_from_signed(uo);
    u_rope_fp[2ULL * ih] = ue_fp;
    u_rope_fp[2ULL * ih + 1ULL] = uo_fp;

    const uint64_t ph = static_cast<uint64_t>(t) * static_cast<uint64_t>(omega[(u_loc << log2_Dh) + m]);
    const uint32_t qr = static_cast<uint32_t>(ph >> 32U);
    const uint32_t pr = static_cast<uint32_t>((ph >> 16U) & 0xFFFFULL);
    const uint32_t lr = static_cast<uint32_t>(ph & 0xFFFFULL);
    if (qr >= (1U << 24U)) atomicOr(err_flag, 1U);
    out.qrot_lo[ih] = Fp::from_raw_unchecked(qr & 0xFFFFULL);
    out.qrot_hi[ih] = Fp::from_raw_unchecked((qr >> 16U) & 0xFFULL);
    out.phi[ih] = Fp::from_raw_unchecked(pr);
    out.lo[ih] = Fp::from_raw_unchecked(lr);

    const int64_t amp = static_cast<int64_t>(rope_amp[u_loc]);
    const int32_t craw = t_fn_cos[pr];
    const int32_t sraw = t_fn_sin[pr];
    const int64_t acc_c = static_cast<int64_t>(craw) * amp + Q12_HALF;
    const int64_t cr = acc_c >> Q12_SHIFT;
    const uint64_t rc = static_cast<uint64_t>(acc_c - (cr << Q12_SHIFT));
    if (cr < -65536LL || cr > 65535LL) atomicOr(err_flag, 2U);
    const uint64_t cr_sh = static_cast<uint64_t>(cr + 65536LL);
    out.cr_lo[ih] = Fp::from_raw_unchecked(cr_sh & 0xFFFFULL);
    out.cr_hi[ih] = Fp::from_raw_unchecked((cr_sh >> 16U) & 1ULL);
    out.r_crot[ih] = Fp::from_raw_unchecked(rc);

    const int64_t acc_s = static_cast<int64_t>(sraw) * amp + Q12_HALF;
    const int64_t sr = acc_s >> Q12_SHIFT;
    const uint64_t rs = static_cast<uint64_t>(acc_s - (sr << Q12_SHIFT));
    if (sr < -65536LL || sr > 65535LL) atomicOr(err_flag, 4U);
    const uint64_t sr_sh = static_cast<uint64_t>(sr + 65536LL);
    out.sr_lo[ih] = Fp::from_raw_unchecked(sr_sh & 0xFFFFULL);
    out.sr_hi[ih] = Fp::from_raw_unchecked((sr_sh >> 16U) & 1ULL);
    out.r_srot[ih] = Fp::from_raw_unchecked(rs);

    Fp ye_lo, ye_hi, r_ye, ye_s, ye_d0, ye_d1, ye_d2;
    dev_sat_round_shift12_elem(ue * cr - uo * sr, ye_lo, ye_hi, r_ye, ye_s, ye_d0, ye_d1, ye_d2);
    if (!ye_d2.is_zero()) atomicOr(err_flag, 8U);
    yr_lo[2ULL * ih] = ye_lo;
    yr_hi[2ULL * ih] = ye_hi;
    out.r_ye[ih] = r_ye;
    out.ye_s[ih] = ye_s;
    out.ye_d0[ih] = ye_d0;
    out.ye_d1[ih] = ye_d1;

    Fp yo_lo, yo_hi, r_yo, yo_s, yo_d0, yo_d1, yo_d2;
    dev_sat_round_shift12_elem(ue * sr + uo * cr, yo_lo, yo_hi, r_yo, yo_s, yo_d0, yo_d1, yo_d2);
    if (!yo_d2.is_zero()) atomicOr(err_flag, 16U);
    yr_lo[2ULL * ih + 1ULL] = yo_lo;
    yr_hi[2ULL * ih + 1ULL] = yo_hi;
    out.r_yo[ih] = r_yo;
    out.yo_s[ih] = yo_s;
    out.yo_d0[ih] = yo_d0;
    out.yo_d1[ih] = yo_d1;

    planes_dst[ih] = ue_fp;
    planes_dst[planes_stride + ih] = uo_fp;
    planes_dst[2ULL * planes_stride + ih] = ye_lo;
    planes_dst[3ULL * planes_stride + ih] = ye_hi;
    planes_dst[4ULL * planes_stride + ih] = yo_lo;
    planes_dst[5ULL * planes_stride + ih] = yo_hi;
    planes_dst[6ULL * planes_stride + ih] = dev_fp_from_signed(static_cast<int64_t>(craw));
    planes_dst[7ULL * planes_stride + ih] = dev_fp_from_signed(static_cast<int64_t>(sraw));
}

// Fused HBM-native SwiGLU witness kernel reading U_gate & V_up from T1_X and SiLU from d_silu (-1.41 GB H2D!).
__global__ __launch_bounds__(256) void swiglu_dev_x_kernel(
    size_t n, size_t tdc_base, uint32_t log2_TD,
    const int32_t* __restrict__ d_x_slab,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const int32_t* __restrict__ t_fn_silu,
    SwigluDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t gi = tdc_base + i;
    const size_t u_loc = gi >> log2_TD;
    const size_t tdc = gi & ((size_t{1} << log2_TD) - 1ULL);
    const int32_t g = d_x_slab[(static_cast<size_t>(src_gate[u_loc]) << log2_TD) + tdc];
    const int32_t vu = d_x_slab[(static_cast<size_t>(src_up[u_loc]) << log2_TD) + tdc];
    out.u_gate_fp[i] = dev_fp_from_signed(static_cast<int64_t>(g));
    out.v_up_fp[i] = dev_fp_from_signed(static_cast<int64_t>(vu));

    uint32_t xi = 0U;
    uint32_t sn = 0U;
    uint32_t sp = 0U;
    uint64_t ds = 0ULL;
    if (g < -65536) {
        sn = 1U;
        xi = 0U;
        ds = static_cast<uint64_t>(-65537LL - static_cast<int64_t>(g));
    } else if (g > 65535) {
        sp = 1U;
        xi = 131071U;
        ds = static_cast<uint64_t>(static_cast<int64_t>(g) - 65536LL);
    } else {
        xi = static_cast<uint32_t>(g + 65536);
    }
    out.x_lo[i] = Fp::from_raw_unchecked(xi & 0xFFFFU);
    out.x_hi[i] = Fp::from_raw_unchecked((xi >> 16U) & 1U);
    out.s_neg[i] = Fp::from_raw_unchecked(sn);
    out.s_pos[i] = Fp::from_raw_unchecked(sp);
    out.sd0[i] = Fp::from_raw_unchecked(ds & 0xFFFFULL);
    out.sd1[i] = Fp::from_raw_unchecked((ds >> 16U) & 0xFFFFULL);
    const int32_t lut_val = t_fn_silu[xi];
    if (out.f_idx != nullptr) out.f_idx[i] = Fp::from_raw_unchecked(xi);
    if (out.f_val != nullptr) out.f_val[i] = dev_fp_from_signed(static_cast<int64_t>(lut_val));

    // Exact PublicLuts::lookup_silu(g): 0 for g < -65536, g for g > 65535, lut_val otherwise.
    const int32_t ss = (g < -65536) ? 0 : ((g > 65535) ? g : lut_val);
    const int64_t prod = static_cast<int64_t>(ss) * static_cast<int64_t>(vu);
    Fp ylo, yhi, rp, ys, d0, d1, d2;
    dev_sat_round_shift12_elem(prod, ylo, yhi, rp, ys, d0, d1, d2);
    if (d2.v >= 256ULL) atomicOr(err_flag, 1U);
    out.y_lo[i] = ylo;
    out.y_hi[i] = yhi;
    out.r_p[i] = rp;
    out.y_s[i] = ys;
    out.d0[i] = d0;
    out.d1[i] = d1;
    out.d2[i] = d2;
}

// Fused HBM-native AttnFeat3 + T1_Q_ATTN kernel reading Q_attn directly from T1_X (-100 MB H2D!).
__global__ __launch_bounds__(256) void attn_feat3_dev_x_kernel(
    size_t n, size_t tdc_base, uint32_t log2_D, uint32_t log2_T,
    const int32_t* __restrict__ d_x_slab,
    const uint32_t* __restrict__ src_q,
    const uint32_t* __restrict__ q_scale,
    const int32_t* __restrict__ o_attn,
    const uint64_t* __restrict__ rem_attn,
    const int64_t* __restrict__ z_attn,
    Fp* __restrict__ q_fp_out,
    AttnFeat3DevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t log2_TD = log2_T + log2_D;
    const size_t gi = tdc_base + i;
    const size_t h_loc = gi >> log2_TD;
    const size_t tdc = gi & ((size_t{1} << log2_TD) - 1ULL);
    const size_t ht = i >> log2_D;
    const int32_t qv = d_x_slab[(static_cast<size_t>(src_q[h_loc]) << log2_TD) + tdc];
    q_fp_out[i] = dev_fp_from_signed(static_cast<int64_t>(qv));

    const int64_t qsc = static_cast<int64_t>(q_scale[h_loc]);
    {
        Fp ylo, yhi, qr, qs, d0, d1, d2_dum;
        dev_sat_round_shift12_elem(static_cast<int64_t>(qv) * qsc,
                                   ylo, yhi, qr, qs, d0, d1, d2_dum);
        if (!d2_dum.is_zero()) atomicOr(err_flag, 1U);
        out.qh_ylo[i] = ylo;
        out.qh_yhi[i] = yhi;
        out.qh_r[i] = qr;
        out.qh_s[i] = qs;
        out.qh_d0[i] = d0;
        out.qh_d1[i] = d1;
    }
    {
        const uint64_t o_u24 = static_cast<uint64_t>(static_cast<int64_t>(o_attn[i]) + INT24_MAX + 1LL);
        out.oa_ylo[i] = Fp::from_raw_unchecked(o_u24 & 0xFFFFULL);
        out.oa_yhi[i] = Fp::from_raw_unchecked((o_u24 >> 16U) & 0xFFULL);
    }
    {
        const uint64_t rem = rem_attn[i];
        const uint64_t two_z = static_cast<uint64_t>(2LL * z_attn[ht]);
        if (two_z < 1ULL || rem >= two_z || (two_z >> 32U) >= 256ULL) atomicOr(err_flag, 2U);
        const uint64_t rg = two_z - 1ULL - rem;
        out.ra0[i] = Fp::from_raw_unchecked(rem & 0xFFFFULL);
        out.ra1[i] = Fp::from_raw_unchecked((rem >> 16U) & 0xFFFFULL);
        out.ra2[i] = Fp::from_raw_unchecked((rem >> 32U) & 0xFFULL);
        out.rg0[i] = Fp::from_raw_unchecked(rg & 0xFFFFULL);
        out.rg1[i] = Fp::from_raw_unchecked((rg >> 16U) & 0xFFFFULL);
        out.rg2[i] = Fp::from_raw_unchecked((rg >> 32U) & 0xFFULL);
    }
}

__global__ __launch_bounds__(256, 2) void tree1_attn_idle_tri_kernel(
    size_t n_tri, uint32_t T, uint32_t log2_T, uint32_t log2_Th, uint32_t raw_exp_0,
    uint8_t* __restrict__ m_win_u8,
    uint32_t* __restrict__ e_tri_u32,
    uint32_t* __restrict__ m_peak_u32,
    uint16_t* __restrict__ dout0_u16,
    uint8_t* __restrict__ dout1_u8) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tri) return;
    const uint32_t b = static_cast<uint32_t>(idx & (static_cast<size_t>(T) - 1ULL));
    const uint32_t a = static_cast<uint32_t>((idx >> log2_T) & ((size_t{1} << log2_Th) - 1ULL));
    const bool eq = (a == b);
    const uint32_t dout = eq ? 0U : ((a > b ? (a - b) : (b - a)) - 1U);
    if (m_win_u8 != nullptr) m_win_u8[idx] = eq ? uint8_t{1} : uint8_t{0};
    if (e_tri_u32 != nullptr) e_tri_u32[idx] = eq ? raw_exp_0 : 0U;
    if (m_peak_u32 != nullptr) m_peak_u32[idx] = eq ? 1U : 0U;
    if (dout0_u16 != nullptr) dout0_u16[idx] = static_cast<uint16_t>(dout & 0xFFFFU);
    if (dout1_u8 != nullptr) dout1_u8[idx] = static_cast<uint8_t>((dout >> 16U) & 0xFFU);
}

__global__ __launch_bounds__(256, 2) void tree1_attn_idle_row_kernel(
    size_t n_rows, uint32_t T, uint32_t Th, bool u8_idx,
    uint8_t* __restrict__ jpeak_dst,
    uint8_t* __restrict__ bpk_tri_u8,
    uint8_t* __restrict__ apk_dst,
    uint8_t* __restrict__ bpk_dst) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    const uint32_t t = static_cast<uint32_t>(idx & (static_cast<size_t>(T) - 1ULL));
    const bool lo = (t < Th);
    const uint32_t tv = lo ? t : 0U;
    if (bpk_tri_u8 != nullptr) bpk_tri_u8[idx] = lo ? uint8_t{1} : uint8_t{0};
    if (u8_idx) {
        if (jpeak_dst != nullptr) jpeak_dst[idx] = static_cast<uint8_t>(t);
        if (apk_dst != nullptr) apk_dst[idx] = static_cast<uint8_t>(tv);
        if (bpk_dst != nullptr) bpk_dst[idx] = static_cast<uint8_t>(tv);
    } else {
        if (jpeak_dst != nullptr) reinterpret_cast<uint16_t*>(jpeak_dst)[idx] = static_cast<uint16_t>(t);
        if (apk_dst != nullptr) reinterpret_cast<uint16_t*>(apk_dst)[idx] = static_cast<uint16_t>(tv);
        if (bpk_dst != nullptr) reinterpret_cast<uint16_t*>(bpk_dst)[idx] = static_cast<uint16_t>(tv);
    }
}

struct Tree1U32Limbs {
    Fp* lo;
    Fp* hi;
    __device__ __forceinline__ void store(size_t i, uint64_t value) const {
        lo[i] = Fp::from_raw_unchecked(value & 0xffffULL);
        hi[i] = Fp::from_raw_unchecked((value >> 16U) & 0xffffULL);
    }
};

struct Tree1NormGroupOut {
    Tree1U32Limbs sg, sgm, rs, gs, hh, ri, rm, gi;
};

__global__ __launch_bounds__(256, 2) void tree1_norm_group_kernel(
    size_t n, const uint64_t* sigma, const uint64_t* sg_in, const uint64_t* hh,
    const uint64_t* ri_in, const uint64_t* rm_in, Tree1NormGroupOut out, uint32_t* err) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t sg = sg_in[i];
    const uint64_t rs = sigma[i] - sg * sg;
    const uint64_t gs = 2ULL * sg - rs;
    const uint64_t ri = ri_in[i];
    const uint64_t rm = rm_in[i];
    constexpr uint64_t limit = 1ULL << 32U;
    if (sg == 0 || sg >= limit || rm >= sg || ri >= limit || rs >= limit || gs >= limit) atomicOr(err, 1U);
    out.sg.store(i, sg);
    out.sgm.store(i, sg - 1ULL);
    out.rs.store(i, rs);
    out.gs.store(i, gs);
    out.hh.store(i, hh[i]);
    out.ri.store(i, ri);
    out.rm.store(i, rm);
    out.gi.store(i, sg - 1ULL - rm);
}

__global__ __launch_bounds__(256, 2) void tree1_greedy_kernel(
    size_t n, size_t live, const int32_t* z, const int64_t* delta,
    Fp* logit, Fp* lo, Fp* hi, uint32_t* err) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t dg = i < live ? delta[i] : 0LL;
    if (dg < 0LL || dg >= (1LL << 24U)) atomicOr(err, 1U);
    logit[i] = i < live ? dev_fp_from_signed(z[i]) : Fp::zero();
    lo[i] = Fp::from_raw_unchecked(static_cast<uint64_t>(dg) & 0xffffULL);
    hi[i] = Fp::from_raw_unchecked((static_cast<uint64_t>(dg) >> 16U) & 0xffULL);
}

__global__ __launch_bounds__(256, 2) void tree1_rope_planes_kernel(
    size_t n, size_t stride, const int32_t* u, const Fp* lo, const Fp* hi,
    const int32_t* c, const int32_t* s, Fp* dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = dev_fp_from_signed(u[2ULL * i]);
    dst[stride + i] = dev_fp_from_signed(u[2ULL * i + 1ULL]);
    dst[2ULL * stride + i] = lo[2ULL * i];
    dst[3ULL * stride + i] = hi[2ULL * i];
    dst[4ULL * stride + i] = lo[2ULL * i + 1ULL];
    dst[5ULL * stride + i] = hi[2ULL * i + 1ULL];
    dst[6ULL * stride + i] = dev_fp_from_signed(c[i]);
    dst[7ULL * stride + i] = dev_fp_from_signed(s[i]);
}

__global__ __launch_bounds__(256, 2) void tree1_attn_mmax_kernel(
    size_t n, uint32_t T, uint32_t log2_Th, const int64_t* mmax, Fp* lo, Fp* rev, Fp* hi) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t Th = T / 2U;
    const size_t h = i >> log2_Th;
    const size_t a = i & (Th - 1U);
    lo[i] = dev_fp_from_signed(mmax[h * T + a]);
    rev[i] = dev_fp_from_signed(mmax[h * T + (T - 1U - a)]);
    hi[i] = dev_fp_from_signed(mmax[h * T + Th + a]);
}

__global__ __launch_bounds__(256, 2) void tree1_attn_ile_kernel(size_t n, uint32_t T, Fp* dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Fp::from_raw_unchecked((i % T) <= (i / T));
}

template <typename T>
__device__ __forceinline__ T dev_select_load(bool pick_lo, const T* p_lo, const T* p_hi, size_t idx) {
    return (pick_lo ? p_lo : p_hi)[idx];
}

// Sub-head AttentionPool kernels supporting arbitrary large T (T = 512, 1024, 2048) within bounded tile scratch.
__global__ __launch_bounds__(256) void attn_tri_fold_subhead_kernel(
    size_t n_tri,
    uint32_t T,
    uint32_t log2_T,
    uint32_t a0,
    uint32_t ac,
    AttnTriDevIn in_lo,
    AttnTriDevIn in_hi,
    AttnTriDevOut out,
    uint32_t* __restrict__ err_flag) {
    const size_t dst_ab = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (dst_ab >= n_tri) return;

    const uint32_t b = static_cast<uint32_t>(dst_ab & (static_cast<size_t>(T) - 1ULL));
    const uint32_t a_rel = static_cast<uint32_t>(dst_ab >> log2_T);
    const uint32_t a = a0 + a_rel;
    const bool is_le = (b <= a);
    const size_t src_ij = is_le
        ? ((static_cast<size_t>(a_rel) << log2_T) + b)
        : ((static_cast<size_t>(ac - 1U - a_rel) << log2_T) + (T - 1U - b));

    out.m_win[dst_ab] = Fp::from_raw_unchecked(dev_select_load(is_le, in_lo.m_win, in_hi.m_win, src_ij));
    out.b_big[dst_ab] = Fp::from_raw_unchecked(dev_select_load(is_le, in_lo.b_big, in_hi.b_big, src_ij));
    out.e_tri[dst_ab] = Fp::from_raw_unchecked(dev_select_load(is_le, in_lo.e_attn, in_hi.e_attn, src_ij));
    out.u_diff[dst_ab] = dev_fp_from_signed(dev_select_load(is_le, in_lo.u_diff, in_hi.u_diff, src_ij));

    {
        const uint32_t di = dev_select_load(is_le, in_lo.d_in, in_hi.d_in, src_ij);
        const uint32_t do_ = dev_select_load(is_le, in_lo.d_out, in_hi.d_out, src_ij);
        if (di >= (1U << 24) || do_ >= (1U << 24)) atomicOr(err_flag, 1U);
        out.din0[dst_ab] = Fp::from_raw_unchecked(di & 0xFFFFU);
        out.din1[dst_ab] = Fp::from_raw_unchecked((di >> 16) & 0xFFU);
        out.dout0[dst_ab] = Fp::from_raw_unchecked(do_ & 0xFFFFU);
        out.dout1[dst_ab] = Fp::from_raw_unchecked((do_ >> 16) & 0xFFU);
    }

    {
        const int64_t sqk_v = dev_select_load(is_le, in_lo.s_qk, in_hi.s_qk, src_ij);
        out.s_qk[dst_ab] = dev_fp_from_signed(sqk_v);
        const int64_t sqk_sh_i = sqk_v + (1LL << 47);
        if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
            atomicOr(err_flag, 2U);
        }
        const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
        out.sqk0[dst_ab] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
        out.sqk1[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
        out.sqk2[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);
    }

    {
        const int64_t rqk_v = dev_select_load(is_le, in_lo.r_qk, in_hi.r_qk, src_ij);
        if (rqk_v < 0LL || rqk_v >= 4096LL) atomicOr(err_flag, 4U);
        out.r_qk[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
    }

    {
        const uint32_t ui = dev_select_load(is_le, in_lo.u_idx, in_hi.u_idx, src_ij);
        if (ui >= T_U16_SIZE) atomicOr(err_flag, 4U);
        out.u_idx[dst_ab] = Fp::from_raw_unchecked(ui);
        if (out.exp_idx != nullptr) {
            out.exp_idx[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_EXP18_OFFSET) + ui);
        }
        if (out.exp_val != nullptr) {
            out.exp_val[dst_ab] = Fp::from_raw_unchecked(dev_select_load(is_le, in_lo.raw_exp, in_hi.raw_exp, src_ij));
        }
    }

    {
        const int64_t dbg_i = dev_select_load(is_le, in_lo.d_big, in_hi.d_big, src_ij);
        if (dbg_i < 0LL || static_cast<uint64_t>(dbg_i) >= (1ULL << 48)) {
            atomicOr(err_flag, 8U);
        }
        const uint64_t dbg = static_cast<uint64_t>(dbg_i);
        out.db0[dst_ab] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
        out.db1[dst_ab] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
        out.db2[dst_ab] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
    }
}

__global__ __launch_bounds__(256) void attn_diag_subhead_kernel(
    uint32_t ac,
    const int64_t* __restrict__ s_qk,
    const uint32_t* __restrict__ b_big,
    const uint32_t* __restrict__ e_attn,
    const int64_t* __restrict__ r_qk,
    const uint32_t* __restrict__ u_idx,
    const uint32_t* __restrict__ raw_exp,
    const int64_t* __restrict__ d_big,
    AttnDiagDevOut out,
    uint32_t* __restrict__ err_flag) {
    const uint32_t dst_d = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_d >= ac) return;

    const int64_t sqk_v = s_qk[dst_d];
    out.sqk_d[dst_d] = dev_fp_from_signed(sqk_v);
    out.bbig_d[dst_d] = Fp::from_raw_unchecked(b_big[dst_d]);
    out.e_diag[dst_d] = Fp::from_raw_unchecked(e_attn[dst_d]);

    const int64_t sqk_sh_i = sqk_v + (1LL << 47);
    if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
        atomicOr(err_flag, 1U);
    }
    const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
    out.sqkd0[dst_d] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
    out.sqkd1[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
    out.sqkd2[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);

    const int64_t rqk_v = r_qk[dst_d];
    const uint32_t ui = u_idx[dst_d];
    if (rqk_v < 0LL || rqk_v >= 4096LL || ui >= T_U16_SIZE) atomicOr(err_flag, 2U);
    out.r_qkd[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
    out.uidx_d[dst_d] = Fp::from_raw_unchecked(ui);
    if (out.expd_idx != nullptr) {
        out.expd_idx[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(T_FN_EXP18_OFFSET) + ui);
    }
    if (out.expd_val != nullptr) {
        out.expd_val[dst_d] = Fp::from_raw_unchecked(raw_exp[dst_d]);
    }

    const int64_t dbg_i = d_big[dst_d];
    if (dbg_i < 0LL || static_cast<uint64_t>(dbg_i) >= (1ULL << 48)) {
        atomicOr(err_flag, 8U);
    }
    const uint64_t dbg = static_cast<uint64_t>(dbg_i);
    out.dbd0[dst_d] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
    out.dbd1[dst_d] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
    out.dbd2[dst_d] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
}

__global__ __launch_bounds__(256) void attn_peak_route_subhead_kernel(
    uint32_t T,
    uint32_t log2_T,
    uint32_t a0,
    uint32_t ac,
    const uint32_t* __restrict__ jp_lo,
    const uint32_t* __restrict__ jp_hi,
    Fp* __restrict__ bpk_tri_lo,
    Fp* __restrict__ apk_lo,
    Fp* __restrict__ bpk_lo,
    Fp* __restrict__ dpk0_lo,
    Fp* __restrict__ dpk1_lo,
    Fp* __restrict__ bpk_tri_hi,
    Fp* __restrict__ apk_hi,
    Fp* __restrict__ bpk_hi,
    Fp* __restrict__ dpk0_hi,
    Fp* __restrict__ dpk1_hi,
    unsigned long long* __restrict__ m_attn_peak_u64,
    uint32_t* __restrict__ err_flag) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2U * ac) return;

    if (idx < ac) {
        const uint32_t a_rel = idx;
        const uint32_t t = a0 + a_rel;
        const uint32_t jp = jp_lo[a_rel];
        const bool valid = jp < T && t >= jp;
        if (!valid) atomicOr(err_flag, 1U);
        const uint32_t count = static_cast<uint32_t>(valid);
        const uint32_t d = (t - jp) * count;
        bpk_tri_lo[a_rel] = Fp::from_raw_unchecked(1U);
        apk_lo[a_rel] = Fp::from_raw_unchecked(t * count);
        bpk_lo[a_rel] = Fp::from_raw_unchecked(jp * count);
        dpk0_lo[a_rel] = Fp::from_raw_unchecked(d & 0xFFFFU);
        dpk1_lo[a_rel] = Fp::from_raw_unchecked((d >> 16) & 0xFFU);
        const size_t dst_ab = (static_cast<size_t>(a_rel) << log2_T) + (count != 0U ? jp : t);
        atomicAdd(&m_attn_peak_u64[dst_ab], static_cast<unsigned long long>(count));
    } else {
        const uint32_t r = idx - ac;
        const uint32_t t = (T - a0 - ac) + r;
        const uint32_t jp = jp_hi[r];
        const uint32_t b_tri = (jp == t) ? 0U : 1U;
        bpk_tri_hi[r] = Fp::from_raw_unchecked(b_tri);
        const bool valid = jp < T && t >= jp + 1U;
        if (b_tri != 0U && !valid) atomicOr(err_flag, 1U);
        const uint32_t count = b_tri * static_cast<uint32_t>(valid);
        const uint32_t a = T - 1U - t;
        const uint32_t b = T - 1U - jp;
        const uint32_t d = (t - jp - 1U) * count;
        apk_hi[r] = Fp::from_raw_unchecked(a * count);
        bpk_hi[r] = Fp::from_raw_unchecked(b * count);
        dpk0_hi[r] = Fp::from_raw_unchecked(d & 0xFFFFU);
        dpk1_hi[r] = Fp::from_raw_unchecked((d >> 16) & 0xFFU);
        const uint32_t a_rel = ac - 1U - r;
        const size_t dst_ab = (static_cast<size_t>(a_rel) << log2_T) + (count != 0U ? b : t);
        atomicAdd(&m_attn_peak_u64[dst_ab], static_cast<unsigned long long>(count));
    }
}

__global__ __launch_bounds__(256, 2) void tree1_attn_mmax_subhead_kernel(
    uint32_t ac,
    const int64_t* __restrict__ mmax_lo_in,
    const int64_t* __restrict__ mmax_hi_in,
    const int64_t* __restrict__ mmax_diag_in,
    Fp* __restrict__ mmax_lo_out,
    Fp* __restrict__ mmax_rev_out,
    Fp* __restrict__ mmax_hi_out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= ac) return;
    mmax_lo_out[r] = dev_fp_from_signed(mmax_lo_in[r]);
    mmax_rev_out[r] = dev_fp_from_signed(mmax_hi_in[ac - 1U - r]);
    mmax_hi_out[r] = dev_fp_from_signed(mmax_diag_in[r]);
}

constexpr size_t kTree1TileCells = 1ULL << 18U;
constexpr size_t kTree1TileInBytes = 32ULL << 20U;
constexpr size_t kTree1TileOutBytes = 56ULL << 20U;
constexpr size_t kTree1FpBatchBytes = 128ULL << 20U;
constexpr size_t kTree1EncodeCells = 1ULL << 15U;
constexpr uint32_t kTree1Block = 256U;
constexpr uint32_t kTree1BlockStrideElems = 1024U;
constexpr uint32_t kTree1HistShards = 32U;
constexpr uint32_t kTree1Bins = T_U16_SIZE + T_U12_SIZE + 256U;

uint32_t tree1_grid(size_t n) {
    return static_cast<uint32_t>((n + kTree1Block - 1U) / kTree1Block);
}

uint32_t tree1_stride_grid(size_t n) {
    return static_cast<uint32_t>((n + kTree1BlockStrideElems - 1U) / kTree1BlockStrideElems);
}

struct Tree1HistInput {
    const Fp* values;
    size_t n;
    uint32_t base;
    uint32_t mask;
};

// Warp-aggregated + 4x-coarsened block-shared hot-bin (0, 128, 2048) histogram kernel (4x fewer blocks & atomics!).
__global__ __launch_bounds__(256, 2) void tree1_histogram_kernel(
    const Tree1HistInput* __restrict__ inputs, unsigned long long* __restrict__ counts, uint32_t* __restrict__ err) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_128;
    __shared__ uint32_t s_2048;
    if (threadIdx.x == 0U) {
        s_zero = 0U;
        s_128 = 0U;
        s_2048 = 0U;
    }
    __syncthreads();

    const auto col = inputs[blockIdx.y];
    const size_t base = static_cast<size_t>(blockIdx.x) * kTree1BlockStrideElems;
    const size_t lim = base + kTree1BlockStrideElems;
    const size_t end = (lim < col.n) ? lim : col.n;
    for (size_t i = base + threadIdx.x; i < end; i += kTree1Block) {
        const uint64_t v = col.values[i].v;
        if (v > col.mask) {
            atomicOr(err, 1U);
        } else {
            const uint32_t vb = static_cast<uint32_t>(v);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            const unsigned active = __activemask();
            const unsigned peers = __match_any_sync(active, vb);
            const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
            if ((threadIdx.x & 31U) == leader) {
                const uint32_t cnt = static_cast<uint32_t>(__popc(peers));
                if (vb == 0U) {
                    atomicAdd(&s_zero, cnt);
                } else if (vb == 128U) {
                    atomicAdd(&s_128, cnt);
                } else if (vb == 2048U) {
                    atomicAdd(&s_2048, cnt);
                } else {
                    const uint32_t bin = col.base + vb;
                    const uint32_t shard = (threadIdx.x + blockIdx.x) & (kTree1HistShards - 1U);
                    atomicAdd(counts + static_cast<size_t>(bin) * kTree1HistShards + shard,
                              static_cast<unsigned long long>(cnt));
                }
            }
#else
            if (vb == 0U) {
                atomicAdd(&s_zero, 1U);
            } else if (vb == 128U) {
                atomicAdd(&s_128, 1U);
            } else if (vb == 2048U) {
                atomicAdd(&s_2048, 1U);
            } else {
                const uint32_t bin = col.base + vb;
                const uint32_t shard = (threadIdx.x + blockIdx.x) & (kTree1HistShards - 1U);
                atomicAdd(counts + static_cast<size_t>(bin) * kTree1HistShards + shard, 1ULL);
            }
#endif
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        const uint32_t shard = (blockIdx.x + blockIdx.y) & (kTree1HistShards - 1U);
        if (s_zero != 0U) {
            atomicAdd(counts + static_cast<size_t>(col.base) * kTree1HistShards + shard,
                      static_cast<unsigned long long>(s_zero));
        }
        if (s_128 != 0U && 128U <= col.mask) {
            atomicAdd(counts + static_cast<size_t>(col.base + 128U) * kTree1HistShards + shard,
                      static_cast<unsigned long long>(s_128));
        }
        if (s_2048 != 0U && 2048U <= col.mask) {
            atomicAdd(counts + static_cast<size_t>(col.base + 2048U) * kTree1HistShards + shard,
                      static_cast<unsigned long long>(s_2048));
        }
    }
}

__global__ __launch_bounds__(256, 2) void tree1_reduce_histogram_kernel(
    const unsigned long long* __restrict__ counts,
    const uint64_t* __restrict__ base_counts,
    uint64_t* __restrict__ sums,
    uint64_t pad16, uint64_t pad12, uint64_t pad8) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t bin = i / kTree1HistShards;
    if (bin >= kTree1Bins) return;
    uint64_t sum = static_cast<uint64_t>(counts[i]);
#pragma unroll
    for (uint32_t d = kTree1HistShards / 2U; d != 0U; d >>= 1U) {
        sum += __shfl_down_sync(0xffffffffU, sum, d);
    }
    if ((i & (kTree1HistShards - 1U)) == 0U) {
        if (base_counts != nullptr) sum += base_counts[bin];
        sum += bin == 0U ? pad16 : (bin == T_U16_SIZE ? pad12 : (bin == T_U16_SIZE + T_U12_SIZE ? pad8 : 0ULL));
        sums[bin] = sum;
    }
}

__global__ __launch_bounds__(256, 2) void tree1_finalize_histogram_kernel(const uint64_t* sums, Fp* output) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= T_U16_SIZE) return;
    const uint64_t* u12 = sums + T_U16_SIZE;
    const uint64_t* u8 = u12 + T_U12_SIZE;
    uint64_t count = sums[b];
    if (b < T_U12_SIZE) count += u12[b];
    if ((b & 15U) == 0U) count += u12[b / 16U];
    if (b < 256U) count += u8[b];
    if ((b & 255U) == 0U) count += u8[b / 256U];
    output[b] = Fp(count);
}

void copy_tree1_to_host(uint8_t* dst, const uint8_t* src, size_t bytes) {
#if defined(__AVX512F__)
    if (bytes >= (64ULL << 10U)) {
        const size_t prefix = (0ULL - reinterpret_cast<uintptr_t>(dst)) & 63ULL;
        std::memcpy(dst, src, prefix);
        size_t i = prefix;
        for (; i + 64ULL <= bytes; i += 64ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_loadu_si512(src + i));
        }
        _mm_sfence();
        std::memcpy(dst + i, src + i, bytes - i);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

using Tree1Codec = CompactFpRowSource::Codec;
constexpr size_t kTree1BatchBytes = 64ULL << 20U;

struct Tree1Storage {
    Tree1Codec codec;
    size_t count;
    size_t offset;
    size_t width;
    uint8_t* host_bytes = nullptr;
    bool on_device = false;
};

Tree1Codec tree1_direct_codec(uint32_t id, const TierConfig& tier, uint32_t T,
                             const OnlinePoolPlan& plan) {
    switch (id) {
        case T1_X: case T1_Y_EMB: case T1_Z_LOGIT_K: case T1_Z_STAR_K: case T1_RES_LIN:
        case T1_U_NORM: case T1_U_EFF: case T1_U_ROPE: case T1_U_GATE: case T1_V_UP:
        case T1_Q_ATTN: case T1_K_ATTN: case T1_V_ATTN:
            return Tree1Codec::I32_MOD_P;
        case T1_LIN_Q_S: case T1_LIN_Y_S: case T1_B_ODD: case T1_NORM_NM_S: case T1_NORM_YN_S:
        case T1_ROPE_CR_HI: case T1_ROPE_SR_HI: case T1_ROPE_YE_S: case T1_ROPE_YO_S:
        case T1_SWI_X_HI: case T1_SWI_S_NEG: case T1_SWI_S_POS: case T1_SWI_Y_S:
        case T1_ATTN_QH_S: case T1_ATTN_MWIN: case T1_ATTN_BBIG: case T1_ATTN_BBIG_DIAG:
        case T1_ATTN_BPK_TRI:
            return Tree1Codec::U8;
        case T1_ATTN_JPEAK: case T1_ATTN_APK: case T1_ATTN_BPK:
            return T <= 256U ? Tree1Codec::U8 : Tree1Codec::U16;
        case T1_WID_EMB:
            return tier.R_cap <= 65536U ? Tree1Codec::U16 : Tree1Codec::U32;
        case T1_R_SLOT: case T1_NORM_R_INV: case T1_ATTN_E_TRI: case T1_ATTN_E_DIAG:
        case T1_ATTN_Z: case T1_M_ATTN_PEAK:
        case T1_M_EMB: case T1_M_LIN_SRC_X: case T1_M_LIN_WID: case T1_M_LIN_SLOT:
        case T1_M_NORM_GRP: case T1_M_BUS_READS:
            return Tree1Codec::U32;
        case T1_M_U16: {
            // Both the unscaled and scaled projections can contribute to one bin.
            uint64_t bound = 0;
            for (uint64_t len : plan.u16_plan.chunk_lens) bound += len;
            for (uint64_t len : plan.u12_plan.chunk_lens) bound += 2ULL * len;
            for (uint64_t len : plan.u8_plan.chunk_lens) bound += 2ULL * len;
            return bound <= UINT32_MAX ? Tree1Codec::U32 : Tree1Codec::FP64;
        }
        default:
            return Tree1Codec::FP64;
    }
}

struct Tree1TileSpan {
    uint8_t* dst;
    const Fp* src;
    size_t len;
    Tree1Codec codec;
};

__global__ __launch_bounds__(256, 2) void tree1_store_tile_kernel(
    const Tree1TileSpan* spans, uint32_t* err) {
    const auto& span = spans[blockIdx.y];
    const size_t base = static_cast<size_t>(blockIdx.x) * kTree1BlockStrideElems;
    const size_t lim = base + kTree1BlockStrideElems;
    const size_t end = (lim < span.len) ? lim : span.len;
    for (size_t i = base + threadIdx.x; i < end; i += kTree1Block) {
        const uint64_t value = span.src[i].v;
        switch (span.codec) {
            case Tree1Codec::FP64:
                reinterpret_cast<Fp*>(span.dst)[i] = Fp::from_raw_unchecked(value);
                break;
            case Tree1Codec::U8:
                if (value > UINT8_MAX) atomicOr(err, 1U);
                span.dst[i] = static_cast<uint8_t>(value);
                break;
            case Tree1Codec::U16:
                if (value > UINT16_MAX) atomicOr(err, 1U);
                reinterpret_cast<uint16_t*>(span.dst)[i] = static_cast<uint16_t>(value);
                break;
            case Tree1Codec::U32:
                if (value > UINT32_MAX) atomicOr(err, 1U);
                reinterpret_cast<uint32_t*>(span.dst)[i] = static_cast<uint32_t>(value);
                break;
            case Tree1Codec::I32_MOD_P: {
                const bool negative = value > INT32_MAX;
                if (negative && value < GOLDILOCKS_P - (1ULL << 31U)) atomicOr(err, 1U);
                reinterpret_cast<uint32_t*>(span.dst)[i] =
                    static_cast<uint32_t>(value - (negative ? GOLDILOCKS_P : 0ULL));
                break;
            }
            default:
                atomicOr(err, 1U);
                break;
        }
    }
}

struct Tree1BatchDescriptors {
    static constexpr size_t kCapacity = 8192;
    Tree1TileSpan outputs[kCapacity];
    Tree1HistInput limbs[kCapacity];
};

// Each bounded tile can contribute one tail descriptor per output table.
constexpr size_t kTree1TileDescriptors = kTree1TileOutBytes / (kTree1EncodeCells * sizeof(Fp)) + 40U;
constexpr size_t kTree1DeviceStageBytes = kTree1BatchBytes + kTree1FpBatchBytes +
    sizeof(Tree1BatchDescriptors);
constexpr size_t kTree1ResidentPackScratch = 2ULL * kTree1DeviceStageBytes + (48ULL << 20U);
constexpr size_t kTree1HostPackScratch = kTree1ResidentPackScratch + 2ULL * kTree1BatchBytes;

struct Tree1PackTile {
    struct RangeTally {
        uint64_t cells = 0;
        uint64_t per_shard_max = 0;
    };
    struct HostCopy {
        uint8_t* dst;
        size_t offset;
        size_t bytes;
    };

    const OnlinePoolPlan& plan;
    std::span<const Tree1Storage> storage;
    uint8_t* device_slab;
    uint8_t* h_input;
    uint8_t* d_input;
    uint8_t* d_output;
    uint8_t* h_batch;
    uint8_t* d_batch;
    cudaStream_t stream;
    cudaEvent_t done;
    std::array<RangeTally, 3>& ranges;
    Tree1BatchDescriptors* h_descs;
    Tree1BatchDescriptors* d_descs;
    std::vector<HostCopy> host_copies{};
    size_t input_used = 0, fp_used = 0, output_used = 0;
    size_t in_bytes = 0, out_bytes = 0, n_outputs = 0, n_limbs = 0;
    size_t max_output_len = 0, max_limb_len = 0;
    bool pending = false;

    template <typename T, typename Fill>
    const T* gather(size_t n, Fill fill) {
        if (n == 0) return nullptr;
        const size_t off = align256(in_bytes);
        in_bytes = off + n * sizeof(T);
        ARCHZKP_CHECK(in_bytes <= kTree1TileInBytes);
        fill(reinterpret_cast<T*>(h_input + input_used + off));
        return reinterpret_cast<const T*>(d_input + input_used + off);
    }

    template <typename V>
    auto input(const V& src, size_t offset, size_t n) {
        using T = typename V::value_type;
        ARCHZKP_CHECK(offset <= src.size() && n <= src.size() - offset);
        return gather<T>(n, [&](T* dst) { parallel_host_memcpy_omp(dst, src.data() + offset, n * sizeof(T)); });
    }

    Fp* table(uint32_t id, size_t offset, size_t n) {
        const auto& dest = storage[id];
        ARCHZKP_CHECK(offset <= dest.count && n <= dest.count - offset);
        const size_t off = align256(out_bytes);
        out_bytes = off + n * sizeof(Fp);
        ARCHZKP_CHECK(out_bytes <= kTree1TileOutBytes);
        uint8_t* dst;
        if (dest.host_bytes == nullptr) {
            dst = device_slab + dest.offset + offset * dest.width;
        } else {
            const size_t batch_off = (output_used + 7ULL) & ~size_t{7};
            const size_t bytes = n * dest.width;
            output_used = batch_off + bytes;
            ARCHZKP_CHECK(output_used <= kTree1BatchBytes);
            dst = d_batch + batch_off;
            host_copies.push_back({dest.host_bytes + offset * dest.width, batch_off, bytes});
        }
        auto* src = reinterpret_cast<Fp*>(d_output + fp_used + off);
        for (size_t i = 0; i < n; i += kTree1EncodeCells) {
            const size_t len = std::min(kTree1EncodeCells, n - i);
            ARCHZKP_CHECK(n_outputs < Tree1BatchDescriptors::kCapacity);
            h_descs->outputs[n_outputs++] = {dst + i * dest.width, src + i, len, dest.codec};
            max_output_len = std::max(max_output_len, len);
        }
        return src;
    }

    Fp* range(uint32_t table_id, size_t offset, size_t n, unsigned kind) {
        constexpr uint32_t bases[] = {0U, T_U16_SIZE, T_U16_SIZE + T_U12_SIZE};
        constexpr uint32_t masks[] = {T_U16_SIZE - 1U, T_U12_SIZE - 1U, 255U};
        Fp* dst = table(table_id, offset, n);
        for (size_t i = 0; i < n; i += kTree1EncodeCells) {
            const size_t len = std::min(kTree1EncodeCells, n - i);
            ARCHZKP_CHECK(n_limbs < Tree1BatchDescriptors::kCapacity);
            h_descs->limbs[n_limbs++] = {dst + i, len, bases[kind], masks[kind]};
            max_limb_len = std::max(max_limb_len, len);
        }
        ranges[kind].cells += n;
        ranges[kind].per_shard_max += (n + kTree1HistShards - 1U) / kTree1HistShards;
        return dst;
    }

    template <typename Id>
    Fp* limb(Id id, size_t offset, size_t n) {
        if constexpr (std::is_same_v<Id, U16SliceId>) {
            const auto& s = plan.u16_plan.slice(id);
            return range(plan.t1_u16_base + s.chunk_idx, s.offset + offset, n, 0U);
        } else if constexpr (std::is_same_v<Id, U12SliceId>) {
            const auto& s = plan.u12_plan.slice(id);
            return range(plan.t1_u12_base + s.chunk_idx, s.offset + offset, n, 1U);
        } else {
            static_assert(std::is_same_v<Id, U8SliceId>);
            const auto& s = plan.u8_plan.slice(id);
            return range(plan.t1_u8_base + s.chunk_idx, s.offset + offset, n, 2U);
        }
    }

    bool has_room() const {
        return input_used <= kTree1BatchBytes - kTree1TileInBytes &&
               fp_used <= kTree1FpBatchBytes - kTree1TileOutBytes &&
               output_used <= kTree1BatchBytes - kTree1TileOutBytes &&
               n_outputs <= Tree1BatchDescriptors::kCapacity - kTree1TileDescriptors;
    }

    void upload() {
        if (in_bytes != 0) {
            check_cuda(cudaMemcpyAsync(d_input + input_used, h_input + input_used, in_bytes,
                                       cudaMemcpyHostToDevice, stream), "tree1 tile H2D");
        }
    }

    void finish_tile() {
        check_cuda(cudaGetLastError(), "tree1 pack tile");
        input_used += align256(in_bytes);
        fp_used += align256(out_bytes);
        in_bytes = out_bytes = 0;
    }

    void submit(unsigned long long* counts, uint32_t* err) {
        if (n_outputs == 0) return;
        if (n_limbs != 0) {
            check_cuda(cudaMemcpyAsync(d_descs->limbs, h_descs->limbs,
                                       n_limbs * sizeof(Tree1HistInput), cudaMemcpyHostToDevice, stream),
                       "tree1 histogram descriptors H2D");
            tree1_histogram_kernel<<<dim3(tree1_stride_grid(max_limb_len), static_cast<uint32_t>(n_limbs)), kTree1Block, 0, stream>>>(
                d_descs->limbs, counts, err);
            check_cuda(cudaGetLastError(), "tree1 histogram batch");
        }
        check_cuda(cudaMemcpyAsync(d_descs->outputs, h_descs->outputs,
                                   n_outputs * sizeof(Tree1TileSpan), cudaMemcpyHostToDevice, stream),
                   "tree1 encode descriptors H2D");
        const dim3 grid(tree1_stride_grid(max_output_len), static_cast<uint32_t>(n_outputs));
        tree1_store_tile_kernel<<<grid, kTree1Block, 0, stream>>>(d_descs->outputs, err);
        check_cuda(cudaGetLastError(), "tree1 encode native batch");
        if (output_used != 0) {
            check_cuda(cudaMemcpyAsync(h_batch, d_batch, output_used, cudaMemcpyDeviceToHost, stream),
                       "tree1 native batch D2H");
        }
        check_cuda(cudaEventRecord(done, stream), "tree1 batch ready");
        pending = true;
    }

    void drain() {
        if (!pending) return;
        check_cuda(cudaEventSynchronize(done), "tree1 batch wait");
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(4) if (output_used >= (2ULL << 20U))
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(host_copies.size()); ++i) {
            const auto& copy = host_copies[static_cast<size_t>(i)];
            copy_tree1_to_host(copy.dst, h_batch + copy.offset, copy.bytes);
        }
        host_copies.clear();
        input_used = fp_used = output_used = 0;
        n_outputs = n_limbs = max_output_len = max_limb_len = 0;
        pending = false;
    }
};

// ============================================================================
// 3. Zero-Contention Warp-Aggregated & Shared-Memory Histogram Kernels
// ============================================================================

// Fast shared-memory per-block histogram + warp __match_any_sync for num_bins <= 4096 (U8, U12).
__global__ __launch_bounds__(256) void accumulate_histogram_smem_kernel(
    const Fp* __restrict__ values,
    size_t n,
    uint32_t num_bins,
    unsigned long long* __restrict__ counts,
    uint32_t* __restrict__ oob_flag) {
    __shared__ unsigned int s_bins[4096];
    for (uint32_t b = threadIdx.x; b < num_bins; b += blockDim.x) {
        s_bins[b] = 0U;
    }
    __syncthreads();

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t v = values[i].v;
        if (v >= static_cast<uint64_t>(num_bins)) {
            atomicOr(oob_flag, 1U);
            continue;
        }
        const uint32_t vb = static_cast<uint32_t>(v);
        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, vb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        if ((threadIdx.x & 31U) == leader) {
            atomicAdd(&s_bins[vb], static_cast<unsigned int>(__popc(peers)));
        }
    }
    __syncthreads();

    for (uint32_t b = threadIdx.x; b < num_bins; b += blockDim.x) {
        const unsigned int c = s_bins[b];
        if (c != 0U) {
            atomicAdd(&counts[b], static_cast<unsigned long long>(c));
        }
    }
}

// Warp-aggregated global histogram + per-block shared accumulator for bin 0 (U16, FN).
__global__ __launch_bounds__(256) void accumulate_histogram_large_kernel(
    const Fp* __restrict__ values,
    size_t n,
    uint32_t num_bins,
    unsigned long long* __restrict__ counts,
    uint32_t* __restrict__ oob_flag) {
    __shared__ unsigned int s_zero;
    if (threadIdx.x == 0U) s_zero = 0U;
    __syncthreads();

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t v = values[i].v;
        if (v >= static_cast<uint64_t>(num_bins)) {
            atomicOr(oob_flag, 1U);
            continue;
        }
        const uint32_t vb = static_cast<uint32_t>(v);
        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, vb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        if ((threadIdx.x & 31U) == leader) {
            const unsigned int cnt = static_cast<unsigned int>(__popc(peers));
            if (vb == 0U) {
                atomicAdd(&s_zero, cnt);
            } else {
                atomicAdd(&counts[vb], static_cast<unsigned long long>(cnt));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0U && s_zero != 0U) {
        atomicAdd(&counts[0], static_cast<unsigned long long>(s_zero));
    }
}

struct Tree1PackMemory {
    size_t td;
    size_t tri_per_head;
    size_t rh;
    size_t hth;
    size_t atri;
    size_t tri_aux;
    size_t swi_cells;
    size_t fn_bytes;
    std::vector<Tree1Storage> storage;
    size_t native_bytes = 0;
    size_t pack_fold_workspace;

    Tree1PackMemory(const TierConfig& tier, uint32_t T, const OnlinePoolPlan& plan);
};

bool tree1_pack_supported(const TierConfig& tier, uint32_t T) {
    return T >= 2U && std::has_single_bit(T) && T <= (1U << 16U) &&
        tier.D >= 2U && std::has_single_bit(tier.D) && tier.D <= (1U << 16U) &&
        static_cast<uint64_t>(T) * tier.D <= kTree1TileCells;
}

size_t tree1_merkle_keep_bytes(const JointMatrixLayout& layout) noexcept {
    // V3 GPU TreeKeep Half-Merkle retains only n_code * 32B internal nodes when n_code >= 2^22
    // (8.0 GiB on 8B T=128 n_code=2^28 — 8x smaller than V2's 64 GiB full heap).
    // Smaller trees (< 2^22, <= 256 MiB) keep the full 2 * n_code * 32B heap.
    const uint64_t nodes = (layout.n_code >= (1ULL << 22U)) ? layout.n_code : (2ULL * layout.n_code);
    return static_cast<size_t>(nodes * sizeof(Digest256));
}

Tree1PackMemory::Tree1PackMemory(const TierConfig& tier, uint32_t T, const OnlinePoolPlan& plan)
    : td(static_cast<size_t>(T) * tier.D),
      tri_per_head(static_cast<size_t>(T) * T / 2ULL),
      rh(static_cast<size_t>(tier.B_rope) * (td / 2ULL)),
      hth(static_cast<size_t>(tier.B_attn) * (T / 2U)),
      atri(static_cast<size_t>(tier.B_attn) * tri_per_head),
      tri_aux(tri_per_head + 2ULL * hth + atri),
      swi_cells(static_cast<size_t>(tier.B_swiglu) * td),
      fn_bytes((8ULL * rh + swi_cells + tri_aux + 2ULL * hth) * sizeof(Fp)) {
    storage.reserve(plan.t1_total_tables);
    for (uint32_t id = 0; id < plan.t1_total_tables; ++id) {
        size_t count = static_cast<size_t>(plan.jagged_t1.slices[id].exact_elems);
        Tree1Codec codec;
        if (id >= plan.t1_u8_base) {
            codec = Tree1Codec::U8;
            count = plan.u8_plan.chunk_used[id - plan.t1_u8_base];
        } else if (id >= plan.t1_u12_base) {
            codec = Tree1Codec::U16;
            count = plan.u12_plan.chunk_used[id - plan.t1_u12_base];
        } else if (id >= plan.t1_u16_base) {
            codec = Tree1Codec::U16;
            count = plan.u16_plan.chunk_used[id - plan.t1_u16_base];
        } else {
            codec = tree1_direct_codec(id, tier, T, plan);
        }
        const size_t width = CompactFpRowSource::bytes_per_element(codec);
        storage.push_back({codec, count, 0, width});
        if (count != 0) native_bytes = align256(native_bytes) + count * width;
    }

    const FoldWWorkspace fold(tier.R_cap, tier.D, 3ULL, /*resident=*/true);
    pack_fold_workspace = std::max(fn_bytes + kTree1ResidentPackScratch,
                                   fold.scratch_bytes(false) + kFoldWSafetyReserve);
}

size_t tree1_iop_workspace(const TierConfig& tier, const OnlinePoolPlan& plan) {
    uint32_t max_ell = 12U;
    for (uint32_t ell : plan.logup_metas.back().query_log2_sizes) max_ell = std::max(max_ell, ell);
    // Wave-2 LogUp-GKR uses top_layer <= 27 (12 GiB slab + monic zero-ExtMul d1/d2) for ell >= 29,
    // cutting peak IOP VRAM from 24 GiB to 12 GiB so 8B T=128 retains both ST_W and Tree 1 Half-Merkle.
    const uint32_t rebuilt = (max_ell >= 29U) ? std::min<uint32_t>(5U, max_ell - 28U) : 0U;
    const uint32_t emb_ell = log2_exact_u64(static_cast<uint64_t>(tier.R_cap) * tier.D);
    return (2ULL << 30U) + std::max(CudaLogUpGkrTree::estimate_vram_bytes(max_ell, true, rebuilt),
                                    CudaLogUpGkrTree::estimate_vram_bytes(emb_ell, false, 0));
}

size_t tree1_remaining(size_t free, size_t workspace) noexcept {
    return free > workspace ? free - workspace : 0;
}

size_t partition_tree1_storage(Tree1PackMemory& memory, const OnlinePoolPlan& plan, size_t budget) {
    auto& storage = memory.storage;
    if (budget >= memory.native_bytes) {
        for (auto& table : storage) table.on_device = table.count != 0;
    } else if (budget != 0) {
        // Range chunks are read by every level of their public LogUp query
        // tree, and their slices are also referenced by ZeroCheck.
        std::vector<uint32_t> reads(storage.size(), 1);
        const auto& range_depths = plan.logup_metas.back().query_log2_sizes;
        for (size_t i = 0; i < range_depths.size(); ++i) reads[plan.t1_u16_base + i] += range_depths[i];
        const auto count_slices = [&](const FlatPackPlan& ranges, uint32_t base) {
            for (const auto& slice : ranges.slices) ++reads[base + slice.chunk_idx];
        };
        count_slices(plan.u16_plan, plan.t1_u16_base);
        count_slices(plan.u12_plan, plan.t1_u12_base);
        count_slices(plan.u8_plan, plan.t1_u8_base);
        ++reads[plan.t1_u16_base + plan.dg_l0_chunk];
        ++reads[plan.t1_u8_base + plan.dg_l1_chunk];
        // Direct tables shared by two or more ZeroCheck/LogUp arguments.
        for (uint32_t id : {T1_WID_EMB, T1_Z_LOGIT_K, T1_ACC_LIN, T1_SIGMA_GRP, T1_R_SLOT, T1_NORM_R_INV,
                            T1_ACC_ATTN, T1_ATTN_MWIN, T1_ATTN_SQK, T1_ATTN_E_TRI, T1_ATTN_E_DIAG,
                            T1_ATTN_MMAX, T1_ATTN_BPK_TRI, T1_ATTN_APK, T1_ATTN_BPK, T1_M_NORM_GRP}) {
            ++reads[id];
        }
        std::vector<size_t> order;
        order.reserve(storage.size());
        for (size_t id = 0; id < storage.size(); ++id) {
            if (storage[id].count != 0) order.push_back(id);
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return reads[a] > reads[b]; });
        for (size_t id : order) {
            auto& table = storage[id];
            const size_t bytes = align256(table.count * table.width);
            if (bytes <= budget) {
                table.on_device = true;
                budget -= bytes;
            }
        }
    }

    size_t bytes = 0;
    for (auto& table : storage) {
        if (table.on_device) {
            table.offset = align256(bytes);
            bytes = table.offset + table.count * table.width;
        }
    }
    return bytes;
}

}  // namespace

size_t cuda_tree1_native_pack_vram_bytes(const TierConfig& tier, uint32_t T,
                                        const OnlinePoolPlan& plan) {
    if (!tree1_pack_supported(tier, T)) return 0;
    const Tree1PackMemory memory(tier, T, plan);
    return memory.native_bytes + memory.pack_fold_workspace;
}

Tree1ResidencyPlan cuda_plan_tree1_residency(const TierConfig& tier, uint32_t T, const OnlinePoolPlan& plan,
                                            const RegimeParams& regime, size_t reclaimable_st_w_bytes) {
    Tree1ResidencyPlan result;
    result.iop_workspace = tree1_iop_workspace(tier, plan);
    const std::array layouts{&plan.tree0_layout, &plan.tree1_layout, &plan.tree2_layout, &plan.tree3_layout};
    const size_t pcs_workspace = estimate_pcs_online_late_workspace_bytes(layouts, regime);
    result.post_fold_workspace = std::max<size_t>(result.iop_workspace, pcs_workspace + (2ULL << 30U));
    result.merkle_keep_bytes = tree1_merkle_keep_bytes(plan.tree1_layout);
    if (!tree1_pack_supported(tier, T)) return result;

    const Tree1PackMemory memory(tier, T, plan);
    result.native_bytes = memory.native_bytes;
    const size_t after_reclaim = cuda_query_free_vram_bytes_with_reclaim(reclaimable_st_w_bytes);
    const size_t free = cuda_pools_free_vram_bytes();
    const size_t commit = memory.fn_bytes + estimate_pcs_commit_compact_workspace_bytes(plan.tree1_layout);
    const size_t host_pack = memory.fn_bytes + kTree1HostPackScratch;
    const FoldWWorkspace streamed_fold(tier.R_cap, tier.D, 3, /*resident=*/false);
    const size_t streamed_workspace = streamed_fold.scratch_bytes(false) + kFoldWSafetyReserve;
    // Account for V3 TreeKeep Half-Merkle (n_code * 32B when n_code >= 2^22) whenever VRAM
    // can retain it alongside commit & post-fold workspaces, so Tree 1 commits 100% in VRAM
    // with 0 GiB host Merkle allocation and without unnecessary ST_W eviction on 8B T=128.
    const bool can_afford_merkle_keep =
        after_reclaim > result.post_fold_workspace + result.merkle_keep_bytes &&
        after_reclaim > commit + result.merkle_keep_bytes;
    const size_t merkle_reserve = can_afford_merkle_keep ? result.merkle_keep_bytes : size_t{0};
    const size_t late_reserve = result.post_fold_workspace + merkle_reserve;
    const size_t early_commit = commit + merkle_reserve;
    const auto budget = [&](size_t available, size_t pack_fold) {
        // ST_W can cover the late reserve only after it has served Pool 2.
        const size_t early = std::max(early_commit, pack_fold);
        const size_t late = tree1_remaining(after_reclaim, late_reserve);
        if (std::min(tree1_remaining(available, early), late) >= memory.native_bytes) return memory.native_bytes;
        return std::min(tree1_remaining(available, std::max(early, host_pack)), late);
    };

    result.device_budget = budget(free, std::max(memory.pack_fold_workspace,
        reclaimable_st_w_bytes == 0 ? streamed_workspace : size_t{0}));
    if (result.device_budget == memory.native_bytes || reclaimable_st_w_bytes == 0) return result;

    const size_t reclaimed_budget = budget(after_reclaim, std::max(memory.pack_fold_workspace, streamed_workspace));
    const bool oversized = tier.tier_id == "8B" && T >= 256U;
    const bool gains_full = reclaimed_budget == memory.native_bytes;
    const bool gains_large = !oversized && reclaimed_budget >= result.device_budget + (8ULL << 30U);
    const size_t min_resident_weight_workspace = std::max({host_pack, memory.pack_fold_workspace, commit});
    const size_t min_streamed_weight_workspace = std::max(min_resident_weight_workspace, streamed_workspace);
    const bool needs_pack_space = free < min_resident_weight_workspace && after_reclaim >= min_streamed_weight_workspace;
    if (gains_full || gains_large || needs_pack_space) {
        result.device_budget = reclaimed_budget;
        result.evict_weights_before_pack = true;
    }
    return result;
}

bool cuda_pack_tree1_compact(const StaticModelBundle& model,
                             const TokenizerSpec& tok,
                             const BatchWitnessBus& bus,
                             const OnlinePoolPlan& plan,
                             uint32_t prompt_len,
                             uint32_t response_len,
                             std::vector<int32_t>& logits_out,
                             std::shared_ptr<const CompactFpRowSource>& source,
                             GpuTree1FnPlanes& fn_planes,
                             size_t device_budget,
                             const detail::PoolsModelDescriptors* desc_opt) {
    const auto& tier = model.tier;
    const uint32_t T = bus.T, Th = T / 2U, D = tier.D;
    if (!tree1_pack_supported(tier, T)) return false;
    std::shared_ptr<const detail::PoolsModelDescriptors> local_desc;
    const detail::PoolsModelDescriptors* desc = desc_opt;
    if (desc == nullptr) {
        local_desc = detail::get_or_build_pools_model_descriptors(model, T);
        desc = local_desc.get();
    }
    Tree1PackMemory memory(tier, T, plan);
    const size_t td = memory.td, tri_per_head = memory.tri_per_head, rh = memory.rh;
    const size_t hth = memory.hth, tri_aux = memory.tri_aux;
    const size_t swi_cells = memory.swi_cells, fn_bytes = memory.fn_bytes;
    auto& storage = memory.storage;
    const size_t free_bytes = cuda_pools_free_vram_bytes();
    if (free_bytes < fn_bytes + kTree1ResidentPackScratch) return false;
    const uint32_t log2_T = host_log2_pow2(T), log2_Th = log2_T - 1U;
    const uint32_t log2_D = host_log2_pow2(D), log2_TD = log2_T + log2_D;
    const auto& layout = plan.tree1_layout;
    const bool can_stream = free_bytes >= fn_bytes + kTree1HostPackScratch;
    device_budget = std::min(device_budget, tree1_remaining(free_bytes, memory.pack_fold_workspace));
    if (device_budget < memory.native_bytes) {
        if (!can_stream) return false;
        device_budget = std::min(device_budget, tree1_remaining(free_bytes, fn_bytes + kTree1HostPackScratch));
    }
    const size_t resident_bytes = partition_tree1_storage(memory, plan, device_budget);

    auto alloc_bytes = [](size_t bytes) -> std::shared_ptr<uint8_t> {
        if (bytes == 0) return {};
        uint8_t* ptr = nullptr;
        if (!try_cuda_alloc(&ptr, bytes, "tree1 allocation")) return {};
        return {ptr, [](uint8_t* p) { (void)cudaFree(p); }};
    };
    auto alloc_fp = [&](size_t n) -> std::shared_ptr<Fp> {
        auto bytes = alloc_bytes(n * sizeof(Fp));
        auto* ptr = reinterpret_cast<Fp*>(bytes.get());
        return {std::move(bytes), ptr};
    };
    GpuTree1FnPlanes planes{alloc_fp(8ULL * rh), alloc_fp(swi_cells), alloc_fp(tri_aux), alloc_fp(2ULL * hth)};
    if ((rh != 0 && !planes.rope) || (swi_cells != 0 && !planes.swiglu) ||
        !planes.attn_tri || (hth != 0 && !planes.attn_diag)) {
        return false;
    }
    const auto slab = alloc_bytes(resident_bytes);
    if (!slab && resident_bytes != 0) {
        for (auto& table : storage) table.on_device = false;
    }
    const bool stream_native = !slab || std::any_of(storage.begin(), storage.end(), [](const auto& table) {
        return table.count != 0 && !table.on_device;
    });
    if (stream_native && !can_stream) return false;

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    ctx.ensure_pin_in(kTree1BatchBytes);
    ctx.ensure_pin_out0(sizeof(Tree1BatchDescriptors));
    const auto tile_device = alloc_bytes(2ULL * kTree1DeviceStageBytes);
    const auto batch_device = stream_native ? alloc_bytes(2ULL * kTree1BatchBytes) : std::shared_ptr<uint8_t>{};
    if (!tile_device || (stream_native && !batch_device)) return false;

    std::array<std::shared_ptr<uint8_t>, 2> batch_host;
    std::vector<std::shared_ptr<const void>> host_owners;
    if (stream_native) {
        for (auto& buf : batch_host) {
            uint8_t* ptr = nullptr;
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&ptr), kTree1BatchBytes, cudaHostAllocDefault),
                       "tree1 native output ring");
            buf = {ptr, [](uint8_t* p) { (void)cudaFreeHost(p); }};
        }
        for (auto& table : storage) {
            if (table.count == 0 || (slab && table.on_device)) continue;
            if (table.codec == Tree1Codec::FP64) {
                auto values = std::make_shared<AlignedFpBuffer>(table.count, /*zero_init_parallel=*/false);
                table.host_bytes = reinterpret_cast<uint8_t*>(values->data());
                host_owners.push_back(std::move(values));
            } else {
                auto values = allocate_thp_host_bytes(table.count * table.width);
                table.host_bytes = values.get();
                host_owners.push_back(std::move(values));
            }
        }
    }

    const bool prof_on = pools_cuda_profile_enabled();
    auto now_tp = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    double t_pass0 = 0.0, t_emb_greedy = 0.0, t_linear = 0.0, t_norm = 0.0;
    double t_rope = 0.0, t_swiglu = 0.0, t_attn = 0.0, t_hist = 0.0, t_mult = 0.0;

    const auto& luts = PublicLuts::instance();
    const bool use_dev_x_bus =
        bus.derive_linear_from_acc_and_x && slab != nullptr && storage[T1_X].on_device;
    const size_t n_emb_inc = static_cast<size_t>(tier.B_emb_max) * T;
    const size_t aux_bytes =
        align256(static_cast<size_t>(T_FN_SILU_SIZE) * sizeof(int32_t)) +
        align256(static_cast<size_t>(T_FN_COS_SIZE) * sizeof(int32_t)) +
        align256(static_cast<size_t>(T_FN_SIN_SIZE) * sizeof(int32_t)) +
        align256(static_cast<size_t>(kTree1Bins) * kTree1HistShards * sizeof(unsigned long long)) +
        align256(static_cast<size_t>(kTree1Bins) * sizeof(uint64_t)) +
        align256(static_cast<size_t>(kTree1Bins) * sizeof(uint64_t)) +
        align256(sizeof(uint32_t)) +
        align256(std::max<size_t>(1ULL, n_emb_inc) * sizeof(uint32_t)) +
        (use_dev_x_bus
             ? (align256(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_norm)) * sizeof(uint32_t)) +
                align256(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_norm) * D) * sizeof(uint32_t)) +
                2ULL * align256(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_attn)) * sizeof(uint32_t)))
             : 0ULL);
    DeviceBuf<uint8_t> d_pack_aux(aux_bytes, "tree1 pack aux bundle");
    BumpAlloc aux_ba{d_pack_aux.get(), 0ULL};
    int32_t* d_silu = aux_ba.take<int32_t>(T_FN_SILU_SIZE);
    int32_t* d_cos = aux_ba.take<int32_t>(T_FN_COS_SIZE);
    int32_t* d_sin = aux_ba.take<int32_t>(T_FN_SIN_SIZE);
    unsigned long long* d_counts = aux_ba.take<unsigned long long>(static_cast<size_t>(kTree1Bins) * kTree1HistShards);
    uint64_t* d_base_counts = aux_ba.take<uint64_t>(kTree1Bins);
    uint64_t* d_sums = aux_ba.take<uint64_t>(kTree1Bins);
    uint32_t* d_err = aux_ba.take<uint32_t>(1U);
    uint32_t* d_emb_idx = aux_ba.take<uint32_t>(std::max<size_t>(1ULL, n_emb_inc));
    uint32_t* d_src_norm = use_dev_x_bus ? aux_ba.take<uint32_t>(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_norm))) : nullptr;
    uint32_t* d_valid_norm = use_dev_x_bus ? aux_ba.take<uint32_t>(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_norm) * D)) : nullptr;
    uint32_t* d_src_k = use_dev_x_bus ? aux_ba.take<uint32_t>(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_attn))) : nullptr;
    uint32_t* d_src_v = use_dev_x_bus ? aux_ba.take<uint32_t>(std::max<size_t>(1ULL, static_cast<size_t>(tier.B_attn))) : nullptr;

    uint32_t err = 0;
    PoolsStreamSyncGuard guard{ctx};
    const auto stream = ctx.streams[0];
    check_cuda(cudaMemsetAsync(d_counts, 0, sizeof(unsigned long long) * kTree1Bins * kTree1HistShards, stream),
               "tree1 histogram clear");
    check_cuda(cudaMemcpyAsync(d_base_counts, desc->idle_hist_base_counts.data(),
                               sizeof(uint64_t) * kTree1Bins, cudaMemcpyHostToDevice, stream),
               "tree1 histogram base H2D");
    check_cuda(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), stream), "tree1 error clear");
    check_cuda(cudaMemcpyAsync(d_silu, luts.t_fn_out.data() + T_FN_SILU_OFFSET, T_FN_SILU_SIZE * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream), "tree1 SiLU table H2D");
    if (use_dev_x_bus) {
        check_cuda(cudaMemcpyAsync(d_cos, luts.t_fn_out.data() + T_FN_COS_OFFSET, T_FN_COS_SIZE * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "tree1 cos table H2D");
        check_cuda(cudaMemcpyAsync(d_sin, luts.t_fn_out.data() + T_FN_SIN_OFFSET, T_FN_SIN_SIZE * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "tree1 sin table H2D");
    }
    tree1_attn_ile_kernel<<<tree1_grid(tri_per_head), kTree1Block, 0, stream>>>(tri_per_head, T, planes.attn_tri.get());
    check_cuda(cudaGetLastError(), "tree1 attention triangle selector");

    // Helper: fill a contiguous range [offset, offset + count) of any native-codec Tree 1 table with a constant.
    auto fill_table_const = [&](uint32_t tid, size_t offset, size_t count, uint64_t val, cudaStream_t st) {
        if (count == 0ULL) return;
        const auto& dest = storage[tid];
        ARCHZKP_CHECK(offset <= dest.count && count <= dest.count - offset);
        const size_t bytes = count * dest.width;
        if (dest.host_bytes != nullptr) {
            uint8_t* dst = dest.host_bytes + offset * dest.width;
            if (val == 0ULL) {
                std::memset(dst, 0, bytes);
            } else if (dest.codec == Tree1Codec::U8) {
                std::memset(dst, static_cast<int>(val & 0xFFULL), bytes);
            } else if (dest.codec == Tree1Codec::U16) {
                std::fill_n(reinterpret_cast<uint16_t*>(dst), count, static_cast<uint16_t>(val));
            } else if (dest.codec == Tree1Codec::U32) {
                std::fill_n(reinterpret_cast<uint32_t*>(dst), count, static_cast<uint32_t>(val));
            } else {
                ARCHZKP_CHECK(dest.codec == Tree1Codec::FP64);
                std::fill_n(reinterpret_cast<Fp*>(dst), count, Fp::from_raw_unchecked(val));
            }
            return;
        }
        uint8_t* dst = slab.get() + dest.offset + offset * dest.width;
        if (val == 0ULL) {
            check_cuda(cudaMemsetAsync(dst, 0, bytes, st), "tree1 idle zero");
        } else if (dest.codec == Tree1Codec::U8) {
            check_cuda(cudaMemsetAsync(dst, static_cast<int>(val & 0xFFULL), bytes, st), "tree1 idle u8");
        } else if (dest.codec == Tree1Codec::U16) {
            tree1_fill_u16_kernel<<<tree1_grid(count), kTree1Block, 0, st>>>(
                reinterpret_cast<uint16_t*>(dst), count, static_cast<uint16_t>(val));
        } else if (dest.codec == Tree1Codec::U32) {
            tree1_fill_u32_kernel<<<tree1_grid(count), kTree1Block, 0, st>>>(
                reinterpret_cast<uint32_t*>(dst), count, static_cast<uint32_t>(val));
        } else {
            ARCHZKP_CHECK(dest.codec == Tree1Codec::FP64);
            tree1_fill_fp_kernel<<<tree1_grid(count), kTree1Block, 0, st>>>(
                reinterpret_cast<Fp*>(dst), count, Fp::from_raw_unchecked(val));
        }
    };
    auto fill_limb_const = [&](auto id, size_t offset, size_t count, uint64_t val, cudaStream_t st) {
        using Id = decltype(id);
        if constexpr (std::is_same_v<Id, U16SliceId>) {
            const auto& s = plan.u16_plan.slice(id);
            fill_table_const(plan.t1_u16_base + s.chunk_idx, s.offset + offset, count, val, st);
        } else if constexpr (std::is_same_v<Id, U12SliceId>) {
            const auto& s = plan.u12_plan.slice(id);
            fill_table_const(plan.t1_u12_base + s.chunk_idx, s.offset + offset, count, val, st);
        } else {
            static_assert(std::is_same_v<Id, U8SliceId>);
            const auto& s = plan.u8_plan.slice(id);
            fill_table_const(plan.t1_u8_base + s.chunk_idx, s.offset + offset, count, val, st);
        }
    };
    auto fill_fp_dev = [&](Fp* dst, size_t count, Fp val, cudaStream_t st) {
        if (count == 0ULL) return;
        if (val.v == 0ULL) {
            check_cuda(cudaMemsetAsync(dst, 0, count * sizeof(Fp), st), "tree1 idle fp zero");
        } else {
            tree1_fill_fp_kernel<<<tree1_grid(count), kTree1Block, 0, st>>>(dst, count, val);
        }
    };

    // Pass 0: Direct native I32_MOD_P upload of active runs ONLY (zero Fp round-trip, zero idle copy!)
    // When use_dev_x_bus is true, T1_U_NORM/T1_U_EFF/T1_K_ATTN/T1_V_ATTN are gathered directly on HBM from T1_X!
    const auto p0_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    {
        unsigned copy_slot = 0U;
        bool copy_pending[2] = {false, false};
        auto copy_i32_active_runs = [&](uint32_t tid, const auto& src_vec, size_t elems_per_slot,
                                        const std::vector<detail::PoolsSlotRun>& active_runs) {
            const auto& dest = storage[tid];
            ARCHZKP_CHECK(dest.codec == Tree1Codec::I32_MOD_P && src_vec.size() == dest.count);
            if (dest.count == 0ULL) return;
            if (dest.host_bytes != nullptr) {
                std::memset(dest.host_bytes, 0, dest.count * sizeof(int32_t));
                for (const auto& run : active_runs) {
                    const size_t elem_off = static_cast<size_t>(run.start) * elems_per_slot;
                    const size_t bytes = static_cast<size_t>(run.count) * elems_per_slot * sizeof(int32_t);
                    parallel_host_memcpy_omp(dest.host_bytes + elem_off * sizeof(int32_t),
                                             src_vec.data() + elem_off, bytes);
                }
                return;
            }
            check_cuda(cudaMemsetAsync(slab.get() + dest.offset, 0, dest.count * sizeof(int32_t), ctx.streams[0]),
                       "tree1 direct i32 clear");
            check_cuda(cudaEventRecord(ctx.done_ev[0], ctx.streams[0]), "tree1 direct i32 clear ev");
            check_cuda(cudaStreamWaitEvent(ctx.streams[1], ctx.done_ev[0], 0U), "tree1 direct i32 clear wait");
            copy_pending[0] = true;
            for (const auto& run : active_runs) {
                const size_t total_bytes = static_cast<size_t>(run.count) * elems_per_slot * sizeof(int32_t);
                const size_t base_byte_off = static_cast<size_t>(run.start) * elems_per_slot * sizeof(int32_t);
                const auto* src_base = reinterpret_cast<const uint8_t*>(src_vec.data()) + base_byte_off;
                uint8_t* dst_base = slab.get() + dest.offset + base_byte_off;
                for (size_t off = 0ULL; off < total_bytes; off += kTree1BatchBytes) {
                    if (copy_pending[copy_slot]) {
                        check_cuda(cudaEventSynchronize(ctx.done_ev[copy_slot]), "tree1 direct i32 sync");
                        copy_pending[copy_slot] = false;
                    }
                    const size_t chunk = std::min(kTree1BatchBytes, total_bytes - off);
                    parallel_host_memcpy_omp(ctx.h_pin_in[copy_slot], src_base + off, chunk);
                    check_cuda(cudaMemcpyAsync(dst_base + off, ctx.h_pin_in[copy_slot], chunk,
                                               cudaMemcpyHostToDevice, ctx.streams[copy_slot]),
                               "tree1 direct i32 H2D");
                    check_cuda(cudaEventRecord(ctx.done_ev[copy_slot], ctx.streams[copy_slot]),
                               "tree1 direct i32 ev");
                    copy_pending[copy_slot] = true;
                    copy_slot ^= 1U;
                }
            }
        };
        copy_i32_active_runs(T1_X, bus.X, td, desc->active_drawer_runs);
        copy_i32_active_runs(T1_Y_EMB, bus.Y_emb, td, desc->active_emb_runs);
        if (use_dev_x_bus) {
            ctx.sync_streams();
            const int32_t* d_x_ro = reinterpret_cast<const int32_t*>(slab.get() + storage[T1_X].offset);
            const bool dev_norm = storage[T1_U_NORM].on_device && storage[T1_U_EFF].on_device;
            if (dev_norm && storage[T1_U_NORM].count != 0ULL) {
                check_cuda(cudaMemcpyAsync(d_src_norm, model.src_norm.data(),
                                           model.src_norm.size() * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream), "tree1 src_norm H2D");
                check_cuda(cudaMemcpyAsync(d_valid_norm, model.valid_norm_col.data(),
                                           model.valid_norm_col.size() * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream), "tree1 valid_norm_col H2D");
                tree1_gather_norm_from_x_kernel<<<tree1_grid(storage[T1_U_NORM].count), kTree1Block, 0, stream>>>(
                    storage[T1_U_NORM].count, log2_TD, log2_D, d_x_ro, d_src_norm, d_valid_norm,
                    reinterpret_cast<int32_t*>(slab.get() + storage[T1_U_NORM].offset),
                    reinterpret_cast<int32_t*>(slab.get() + storage[T1_U_EFF].offset));
                check_cuda(cudaGetLastError(), "tree1 gather norm from X");
            } else {
                copy_i32_active_runs(T1_U_NORM, bus.U_norm, td, desc->active_norm_runs);
                copy_i32_active_runs(T1_U_EFF, bus.U_eff, td, desc->active_norm_runs);
            }
            const bool dev_kv = storage[T1_K_ATTN].on_device && storage[T1_V_ATTN].on_device;
            if (dev_kv && storage[T1_K_ATTN].count != 0ULL) {
                check_cuda(cudaMemcpyAsync(d_src_k, model.src_K.data(),
                                           model.src_K.size() * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream), "tree1 src_K H2D");
                check_cuda(cudaMemcpyAsync(d_src_v, model.src_V.data(),
                                           model.src_V.size() * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream), "tree1 src_V H2D");
                tree1_gather_kv_from_x_kernel<<<tree1_grid(storage[T1_K_ATTN].count), kTree1Block, 0, stream>>>(
                    storage[T1_K_ATTN].count, log2_TD, d_x_ro, d_src_k, d_src_v,
                    reinterpret_cast<int32_t*>(slab.get() + storage[T1_K_ATTN].offset),
                    reinterpret_cast<int32_t*>(slab.get() + storage[T1_V_ATTN].offset));
                check_cuda(cudaGetLastError(), "tree1 gather kv from X");
            } else {
                copy_i32_active_runs(T1_K_ATTN, bus.K_attn, td, desc->active_attn_runs);
                copy_i32_active_runs(T1_V_ATTN, bus.V_attn, td, desc->active_attn_runs);
            }
            ctx.sync_streams();
        } else {
            copy_i32_active_runs(T1_U_NORM, bus.U_norm, td, desc->active_norm_runs);
            copy_i32_active_runs(T1_U_EFF, bus.U_eff, td, desc->active_norm_runs);
            copy_i32_active_runs(T1_K_ATTN, bus.K_attn, td, desc->active_attn_runs);
            copy_i32_active_runs(T1_V_ATTN, bus.V_attn, td, desc->active_attn_runs);
            ctx.sync_streams();
        }
    }
    if (prof_on) t_pass0 = ms_since(p0_t0);

    std::array<Tree1PackTile::RangeTally, 3> range_tally{};
    auto make_tile = [&](unsigned slot) -> Tree1PackTile {
        auto* tile = tile_device.get() + slot * kTree1DeviceStageBytes;
        return {plan, storage, slab.get(), ctx.h_pin_in[slot], tile, tile + kTree1BatchBytes,
                batch_host[slot].get(), stream_native ? batch_device.get() + slot * kTree1BatchBytes : nullptr,
                ctx.streams[slot], ctx.done_ev[slot], range_tally,
                reinterpret_cast<Tree1BatchDescriptors*>(ctx.h_pin_out0[slot]),
                reinterpret_cast<Tree1BatchDescriptors*>(tile + kTree1BatchBytes + kTree1FpBatchBytes)};
    };
    Tree1PackTile tiles[] = {make_tile(0), make_tile(1)};
    unsigned slot = 0;
    std::vector<int32_t> logits;
    auto for_tiles_range = [&](size_t begin, size_t count, size_t group_width, auto pack) {
        if (count == 0ULL) return;
        const size_t stride = group_width > kTree1TileCells
            ? kTree1TileCells : (kTree1TileCells / group_width) * group_width;
        const size_t end = begin + count;
        for (size_t i = begin; i < end; i += stride) {
            if (!tiles[slot].has_room()) {
                tiles[slot].submit(d_counts, d_err);
                slot ^= 1U;
                tiles[slot].drain();
            }
            auto& tile = tiles[slot];
            pack(tile, i, std::min(stride, end - i));
            tile.finish_tile();
        }
    };
    auto for_tiles = [&](size_t total, size_t group_width, auto pack) {
        for_tiles_range(0ULL, total, group_width, pack);
    };
    auto convert = [&](const auto& src, uint32_t table) {
        ARCHZKP_CHECK(src.size() == plan.jagged_t1.slices[table].exact_elems);
        using TIn = typename std::decay_t<decltype(src)>::value_type;
        for_tiles(src.size(), 1ULL, [&](Tree1PackTile& tile, size_t i, size_t n) {
            const TIn* in = tile.input(src, i, n);
            Fp* out = tile.table(table, i, n);
            tile.upload();
            const dim3 grid(tree1_grid(n));
            if constexpr (std::is_same_v<TIn, int32_t>) {
                convert_i32_to_fp_kernel<<<grid, kTree1Block, 0, tile.stream>>>(in, n, out);
            } else if constexpr (std::is_same_v<TIn, int64_t>) {
                convert_i64_to_fp_kernel<<<grid, kTree1Block, 0, tile.stream>>>(in, n, out);
            } else if constexpr (std::is_same_v<TIn, uint32_t>) {
                convert_u32_to_fp_kernel<<<grid, kTree1Block, 0, tile.stream>>>(in, n, out);
            } else {
                static_assert(std::is_same_v<TIn, uint64_t>);
                convert_u64_to_fp_kernel<<<grid, kTree1Block, 0, tile.stream>>>(in, n, out);
            }
        });
    };
    auto copy_rows = [&](auto* dst, const auto& src, size_t i, size_t n, size_t width,
                         size_t source_stride, size_t source_base) {
        for (size_t j = 0; j < n;) {
            const size_t col = (i + j) % width;
            const size_t take = std::min(n - j, width - col);
            const size_t off = source_base + ((i + j) / width) * source_stride + col;
            ARCHZKP_CHECK(off <= src.size() && take <= src.size() - off);
            std::memcpy(dst + j, src.data() + off, take * sizeof(*dst));
            j += take;
        }
    };

    const auto emb_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    convert(bus.wid_emb, T1_WID_EMB);
    {
        ARCHZKP_CHECK(prompt_len > 0U && response_len <= bus.K_pad && tok.V_tok <= tok.V_pad);
        const size_t v = tok.V_tok;
        const size_t live = static_cast<size_t>(response_len) * v;
        const size_t start = prompt_len - 1ULL;
        logits.assign(static_cast<size_t>(bus.K_pad) * v, 0);
        for_tiles(bus.K_pad, 1ULL, [&](Tree1PackTile& tile, size_t i, size_t n) {
            const size_t take = std::min<size_t>(i < response_len ? response_len - i : 0ULL, n);
            const auto* z = tile.input(bus.z_star, start + std::min<size_t>(i, response_len), take);
            auto* out = tile.table(T1_Z_STAR_K, i, n);
            tile.upload();
            check_cuda(cudaMemsetAsync(out, 0, n * sizeof(Fp), tile.stream), "tree1 greedy target clear");
            if (take != 0) {
                convert_i32_to_fp_kernel<<<tree1_grid(take), kTree1Block, 0, tile.stream>>>(z, take, out);
            }
        });
        for_tiles(logits.size(), 1ULL, [&](Tree1PackTile& tile, size_t i, size_t n) {
            const size_t take = std::min(i < live ? live - i : size_t{0}, n);
            copy_rows(logits.data() + i, bus.Z_logit, i, take, v, tok.V_pad, start * tok.V_pad);
            const auto* z = tile.input(logits, i, take);
            const auto* delta = tile.gather<int64_t>(take, [&](int64_t* dst) {
                copy_rows(dst, bus.delta_greedy, i, take, v, tok.V_pad, start * tok.V_pad);
            });
            auto* out = tile.table(T1_Z_LOGIT_K, i, n);
            auto* lo = tile.range(plan.t1_u16_base + plan.dg_l0_chunk, plan.dg_l0_offset + i, n, 0U);
            auto* hi = tile.range(plan.t1_u8_base + plan.dg_l1_chunk, plan.dg_l1_offset + i, n, 2U);
            tile.upload();
            tree1_greedy_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                n, take, z, delta, out, lo, hi, d_err);
        });
    }
    if (prof_on) t_emb_greedy = ms_since(emb_t0);

    // Step 2: LinearPool (active runs only; zero-H2D Res_lin directly from HBM T1_X when resident!)
    const auto lin_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    const size_t linear_cells = static_cast<size_t>(tier.N_lin) * td;
    ARCHZKP_CHECK(bus.Acc_lin.size() == linear_cells);
    const bool use_dev_x_for_res = use_dev_x_bus;
    const int32_t* d_x_slab = use_dev_x_for_res
        ? reinterpret_cast<const int32_t*>(slab.get() + storage[T1_X].offset) : nullptr;
    for (const auto& run : desc->active_lin_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * td, static_cast<size_t>(run.count) * td, td,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            const auto* a = tile.input(bus.Acc_lin, i, n);
            const int64_t* z = nullptr;
            const int32_t* res = nullptr;
            const int32_t* bias = nullptr;
            const uint32_t* en = nullptr;
            const uint32_t* src_res = nullptr;
            if (bus.derive_linear_from_acc_and_x) {
                const size_t u_offset = i / td;
                const size_t num_u = (n + td - 1ULL) / td;
                bias = tile.input(model.beta, u_offset * D, num_u * D);
                en = tile.input(model.res_en, u_offset, num_u);
                if (use_dev_x_for_res) {
                    src_res = tile.input(model.src_res, u_offset, num_u);
                } else {
                    res = tile.gather<int32_t>(n, [&](int32_t* dst) {
                        for (size_t j = 0; j < n;) {
                            const size_t u = (i + j) / td;
                            const size_t tdc = (i + j) % td;
                            ARCHZKP_CHECK(u < model.src_res.size());
                            const size_t off = static_cast<size_t>(model.src_res[u]) * td + tdc;
                            const size_t take = std::min(n - j, td - tdc);
                            ARCHZKP_CHECK(off <= bus.X.size() && take <= bus.X.size() - off);
                            std::memcpy(dst + j, bus.X.data() + off, take * sizeof(int32_t));
                            j += take;
                        }
                    });
                }
            } else {
                z = tile.input(bus.Z_lin, i, n);
                res = tile.input(bus.Res_lin, i, n);
            }
            Tree1LinearOut out{
                tile.table(T1_ACC_LIN, i, n), tile.table(T1_RES_LIN, i, n),
                tile.limb(U16_LIN_Q_YLO, i, n), tile.limb(U8_LIN_Q_YHI, i, n), tile.limb(U12_LIN_Q_R, i, n),
                tile.table(T1_LIN_Q_S, i, n), tile.limb(U16_LIN_Q_D0, i, n), tile.limb(U16_LIN_Q_D1, i, n),
                tile.limb(U16_LIN_Q_D2, i, n), tile.limb(U16_LIN_Y_LO, i, n), tile.limb(U8_LIN_Y_HI, i, n),
                tile.table(T1_LIN_Y_S, i, n), tile.limb(U16_LIN_Y_D0, i, n), tile.limb(U16_LIN_Y_D1, i, n),
            };
            tile.upload();
            if (use_dev_x_for_res) {
                tree1_linear_dev_x_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, i & (td - 1ULL), log2_TD, D, a, d_x_slab, src_res, bias, en, out);
            } else if (bus.derive_linear_from_acc_and_x) {
                tree1_linear_kernel<true><<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, log2_TD, D, a, res, nullptr, bias, en, out);
            } else {
                tree1_linear_kernel<false><<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, log2_TD, D, a, res, z, nullptr, nullptr, out);
            }
        });
    }
    for (const auto& run : desc->idle_lin_runs) {
        const size_t off = static_cast<size_t>(run.start) * td;
        const size_t cnt = static_cast<size_t>(run.count) * td;
        fill_table_const(T1_ACC_LIN, off, cnt, 0ULL, stream);
        fill_table_const(T1_RES_LIN, off, cnt, 0ULL, stream);
        fill_table_const(T1_LIN_Q_S, off, cnt, 0ULL, stream);
        fill_table_const(T1_LIN_Y_S, off, cnt, 0ULL, stream);
        fill_limb_const(U16_LIN_Q_YLO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_LIN_Q_YHI, off, cnt, 128ULL, stream);
        fill_limb_const(U12_LIN_Q_R, off, cnt, 2048ULL, stream);
        fill_limb_const(U16_LIN_Q_D0, off, cnt, 0ULL, stream);
        fill_limb_const(U16_LIN_Q_D1, off, cnt, 0ULL, stream);
        fill_limb_const(U16_LIN_Q_D2, off, cnt, 0ULL, stream);
        fill_limb_const(U16_LIN_Y_LO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_LIN_Y_HI, off, cnt, 128ULL, stream);
        fill_limb_const(U16_LIN_Y_D0, off, cnt, 0ULL, stream);
        fill_limb_const(U16_LIN_Y_D1, off, cnt, 0ULL, stream);
    }

    if (prof_on) t_linear = ms_since(lin_t0);

    // Step 3A: RMSNorm (small 2D group tables packed directly; 3D slot tables active runs only + HBM U_eff & inline N_mid!)
    const auto norm_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    convert(bus.sigma_part, T1_SIGMA_PART);
    convert(bus.r_slot, T1_R_SLOT);
    convert(bus.Sigma_grp, T1_SIGMA_GRP);
    convert(bus.b_odd, T1_B_ODD);
    convert(bus.r_inv, T1_NORM_R_INV);
    for_tiles(static_cast<size_t>(tier.G_norm) * T, 1ULL, [&](Tree1PackTile& tile, size_t i, size_t n) {
        const auto* sigma = tile.input(bus.Sigma_grp, i, n);
        const auto* sg = tile.input(bus.sigma_grp, i, n);
        const auto* hh = tile.input(bus.h_half, i, n);
        const auto* ri = tile.input(bus.r_inv, i, n);
        const auto* rm = tile.input(bus.rem_inv, i, n);
        const Tree1NormGroupOut out{
            {tile.limb(U16_NORM_SG_L0, i, n), tile.limb(U16_NORM_SG_L1, i, n)},
            {tile.limb(U16_NORM_SGM1_L0, i, n), tile.limb(U16_NORM_SGM1_L1, i, n)},
            {tile.limb(U16_NORM_RS_L0, i, n), tile.limb(U16_NORM_RS_L1, i, n)},
            {tile.limb(U16_NORM_GS_L0, i, n), tile.limb(U16_NORM_GS_L1, i, n)},
            {tile.limb(U16_NORM_HH_L0, i, n), tile.limb(U16_NORM_HH_L1, i, n)},
            {tile.limb(U16_NORM_RI_L0, i, n), tile.limb(U16_NORM_RI_L1, i, n)},
            {tile.limb(U16_NORM_RM_L0, i, n), tile.limb(U16_NORM_RM_L1, i, n)},
            {tile.limb(U16_NORM_GI_L0, i, n), tile.limb(U16_NORM_GI_L1, i, n)},
        };
        tile.upload();
        tree1_norm_group_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
            n, sigma, sg, hh, ri, rm, out, d_err);
    });
    const bool use_dev_ueff = (slab != nullptr && storage[T1_U_EFF].on_device);
    const int32_t* d_ueff_slab = use_dev_ueff
        ? reinterpret_cast<const int32_t*>(slab.get() + storage[T1_U_EFF].offset) : nullptr;
    for (const auto& run : desc->active_norm_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * td, static_cast<size_t>(run.count) * td, td,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            const int32_t* u_eff = use_dev_ueff ? (d_ueff_slab + i) : tile.input(bus.U_eff, i, n);
            const auto* r_slot = tile.input(bus.r_slot, i / D, n / D);
            const int32_t* n_mid = (use_dev_x_bus && use_dev_ueff) ? nullptr : tile.input(bus.N_mid, i, n);
            const auto* gamma = tile.input(model.gamma, (i / td) * D, ((n + td - 1ULL) / td) * D);
            const NormSlot3DevOut out{
                tile.limb(U16_NORM_NM_YLO, i, n), tile.limb(U8_NORM_NM_YHI, i, n), tile.limb(U12_NORM_NM_R, i, n),
                tile.table(T1_NORM_NM_S, i, n), tile.limb(U16_NORM_NM_D0, i, n), tile.limb(U16_NORM_NM_D1, i, n),
                tile.limb(U16_NORM_NM_D2, i, n), tile.limb(U16_NORM_YN_YLO, i, n), tile.limb(U8_NORM_YN_YHI, i, n),
                tile.limb(U12_NORM_YN_R, i, n), tile.table(T1_NORM_YN_S, i, n),
                tile.limb(U16_NORM_YN_D0, i, n), tile.limb(U16_NORM_YN_D1, i, n),
            };
            tile.upload();
            norm_slot3_witness_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                n, log2_D, log2_T, u_eff, r_slot, n_mid, gamma, out, d_err);
        });
    }
    for (const auto& run : desc->idle_norm_runs) {
        const size_t off = static_cast<size_t>(run.start) * td;
        const size_t cnt = static_cast<size_t>(run.count) * td;
        fill_table_const(T1_NORM_NM_S, off, cnt, 0ULL, stream);
        fill_table_const(T1_NORM_YN_S, off, cnt, 0ULL, stream);
        fill_limb_const(U16_NORM_NM_YLO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_NORM_NM_YHI, off, cnt, 128ULL, stream);
        fill_limb_const(U12_NORM_NM_R, off, cnt, 2048ULL, stream);
        fill_limb_const(U16_NORM_NM_D0, off, cnt, 0ULL, stream);
        fill_limb_const(U16_NORM_NM_D1, off, cnt, 0ULL, stream);
        fill_limb_const(U16_NORM_NM_D2, off, cnt, 0ULL, stream);
        fill_limb_const(U16_NORM_YN_YLO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_NORM_YN_YHI, off, cnt, 128ULL, stream);
        fill_limb_const(U12_NORM_YN_R, off, cnt, 2048ULL, stream);
        fill_limb_const(U16_NORM_YN_D0, off, cnt, 0ULL, stream);
        fill_limb_const(U16_NORM_YN_D1, off, cnt, 0ULL, stream);
    }
    if (prof_on) t_norm = ms_since(norm_t0);

    // Step 3B: RoPE (active runs only; HBM-native from T1_X + LUTs when use_dev_x_bus -> -1.48 GB H2D!)
    const auto rope_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    const size_t tdh = td / 2ULL;
    const size_t dh = static_cast<size_t>(D / 2U);
    for (const auto& run : desc->active_rope_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * tdh, static_cast<size_t>(run.count) * tdh, tdh,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            auto* u = tile.table(T1_U_ROPE, 2ULL * i, 2ULL * n);
            auto* yr_lo = tile.limb(U16_ROPE_Y_LO, 2ULL * i, 2ULL * n);
            auto* yr_hi = tile.limb(U8_ROPE_Y_HI, 2ULL * i, 2ULL * n);
            const RopeHalfDevOut out{
                tile.limb(U16_ROPE_QROT_LO, i, n), tile.limb(U8_ROPE_QROT_HI, i, n),
                tile.limb(U16_ROPE_PHI, i, n), tile.limb(U16_ROPE_LOROT, i, n),
                tile.limb(U16_ROPE_CR_LO, i, n), tile.table(T1_ROPE_CR_HI, i, n),
                tile.limb(U16_ROPE_SR_LO, i, n), tile.table(T1_ROPE_SR_HI, i, n),
                tile.limb(U12_ROPE_R_CROT, i, n), tile.limb(U12_ROPE_R_SROT, i, n),
                tile.table(T1_ROPE_YE_S, i, n), tile.limb(U16_ROPE_YE_D0, i, n),
                tile.limb(U16_ROPE_YE_D1, i, n), tile.limb(U12_ROPE_R_YE, i, n),
                tile.table(T1_ROPE_YO_S, i, n), tile.limb(U16_ROPE_YO_D0, i, n),
                tile.limb(U16_ROPE_YO_D1, i, n), tile.limb(U12_ROPE_R_YO, i, n),
                nullptr, nullptr, nullptr, nullptr,
            };
            if (use_dev_x_bus) {
                const size_t u_off = i / tdh;
                const size_t num_u = (n + tdh - 1ULL) / tdh;
                const auto* src_rope = tile.input(model.src_rope, u_off, num_u);
                const auto* amp = tile.input(model.rope_amp, u_off, num_u);
                const auto* omega = tile.input(model.Omega, u_off * dh, num_u * dh);
                tile.upload();
                tree1_rope_dev_x_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, i & (tdh - 1ULL), rh, log2_TD, log2_D - 1U, d_x_slab, src_rope, amp, omega, d_cos, d_sin,
                    u, yr_lo, yr_hi, out, planes.rope.get() + i, d_err);
            } else {
                const auto* u_rope = tile.input(bus.U_rope, 2ULL * i, 2ULL * n);
                const auto* y_rope = tile.input(bus.Y_rope, 2ULL * i, 2ULL * n);
                const RopeHalfDevIn in{
                    u_rope, tile.input(model.rope_amp, i / tdh, (n + tdh - 1ULL) / tdh),
                    tile.input(bus.q_rot, i, n), tile.input(bus.phi_rot, i, n), tile.input(bus.lo_rot, i, n),
                    tile.input(bus.c_raw, i, n), tile.input(bus.s_raw, i, n),
                    tile.input(bus.c_rot, i, n), tile.input(bus.s_rot, i, n),
                };
                tile.upload();
                convert_i32_to_fp_kernel<<<tree1_grid(2ULL * n), kTree1Block, 0, tile.stream>>>(u_rope, 2ULL * n, u);
                rope_y_split_witness_kernel<<<tree1_grid(2ULL * n), kTree1Block, 0, tile.stream>>>(
                    y_rope, 2ULL * n, yr_lo, yr_hi);
                rope_half_witness_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(n, log2_TD - 1U, in, out, d_err);
                tree1_rope_planes_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, rh, u_rope, yr_lo, yr_hi, in.c_raw, in.s_raw, planes.rope.get() + i);
            }
        });
    }
    if (!desc->idle_rope_runs.empty()) {
        const Fp cos0_fp = Fp::from_signed(luts.lookup_cos(0));
        const Fp sin0_fp = Fp::from_signed(luts.lookup_sin(0));
        const Fp fp_128 = Fp::from_raw_unchecked(128ULL);
        for (const auto& run : desc->idle_rope_runs) {
            const size_t off_h = static_cast<size_t>(run.start) * tdh;
            const size_t cnt_h = static_cast<size_t>(run.count) * tdh;
            const size_t off_f = 2ULL * off_h;
            const size_t cnt_f = 2ULL * cnt_h;
            fill_table_const(T1_U_ROPE, off_f, cnt_f, 0ULL, stream);
            fill_limb_const(U16_ROPE_Y_LO, off_f, cnt_f, 0ULL, stream);
            fill_limb_const(U8_ROPE_Y_HI, off_f, cnt_f, 128ULL, stream);
            fill_limb_const(U16_ROPE_QROT_LO, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U8_ROPE_QROT_HI, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_PHI, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_LOROT, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_CR_LO, off_h, cnt_h, 0ULL, stream);
            fill_table_const(T1_ROPE_CR_HI, off_h, cnt_h, 1ULL, stream);
            fill_limb_const(U16_ROPE_SR_LO, off_h, cnt_h, 0ULL, stream);
            fill_table_const(T1_ROPE_SR_HI, off_h, cnt_h, 1ULL, stream);
            fill_limb_const(U12_ROPE_R_CROT, off_h, cnt_h, 2048ULL, stream);
            fill_limb_const(U12_ROPE_R_SROT, off_h, cnt_h, 2048ULL, stream);
            fill_table_const(T1_ROPE_YE_S, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_YE_D0, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_YE_D1, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U12_ROPE_R_YE, off_h, cnt_h, 2048ULL, stream);
            fill_table_const(T1_ROPE_YO_S, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_YO_D0, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U16_ROPE_YO_D1, off_h, cnt_h, 0ULL, stream);
            fill_limb_const(U12_ROPE_R_YO, off_h, cnt_h, 2048ULL, stream);
            Fp* rp = planes.rope.get();
            fill_fp_dev(rp + 0ULL * rh + off_h, cnt_h, Fp::zero(), stream);
            fill_fp_dev(rp + 1ULL * rh + off_h, cnt_h, Fp::zero(), stream);
            fill_fp_dev(rp + 2ULL * rh + off_h, cnt_h, Fp::zero(), stream);
            fill_fp_dev(rp + 3ULL * rh + off_h, cnt_h, fp_128, stream);
            fill_fp_dev(rp + 4ULL * rh + off_h, cnt_h, Fp::zero(), stream);
            fill_fp_dev(rp + 5ULL * rh + off_h, cnt_h, fp_128, stream);
            fill_fp_dev(rp + 6ULL * rh + off_h, cnt_h, cos0_fp, stream);
            fill_fp_dev(rp + 7ULL * rh + off_h, cnt_h, sin0_fp, stream);
        }
    }
    if (prof_on) t_rope = ms_since(rope_t0);

    // Step 3C: SwiGLU (active runs only; HBM-native from T1_X + d_silu when use_dev_x_bus -> -1.41 GB H2D!)
    const auto swi_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    for (const auto& run : desc->active_swiglu_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * td, static_cast<size_t>(run.count) * td, td,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            const SwigluDevOut out{
                tile.table(T1_U_GATE, i, n), tile.table(T1_V_UP, i, n),
                tile.limb(U16_SWI_X_LO, i, n), tile.table(T1_SWI_X_HI, i, n),
                tile.table(T1_SWI_S_NEG, i, n), tile.table(T1_SWI_S_POS, i, n),
                tile.limb(U16_SWI_SD0, i, n), tile.limb(U16_SWI_SD1, i, n),
                nullptr, planes.swiglu.get() + i,
                tile.limb(U16_SWI_YLO, i, n), tile.limb(U8_SWI_YHI, i, n), tile.limb(U12_SWI_R, i, n),
                tile.table(T1_SWI_Y_S, i, n), tile.limb(U16_SWI_D0, i, n),
                tile.limb(U16_SWI_D1, i, n), tile.limb(U8_SWI_D2, i, n),
            };
            if (use_dev_x_bus) {
                const size_t u_off = i / td;
                const size_t num_u = (n + td - 1ULL) / td;
                const auto* src_g = tile.input(model.src_gate, u_off, num_u);
                const auto* src_u = tile.input(model.src_up, u_off, num_u);
                tile.upload();
                swiglu_dev_x_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, i & (td - 1ULL), log2_TD, d_x_slab, src_g, src_u, d_silu, out, d_err);
            } else {
                const auto* gate = tile.input(bus.U_gate, i, n);
                const auto* up = tile.input(bus.V_up, i, n);
                const auto* silu = tile.input(bus.S_silu, i, n);
                tile.upload();
                swiglu_witness_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, gate, up, silu, d_silu, out, d_err);
            }
        });
    }
    if (!desc->idle_swiglu_runs.empty()) {
        const Fp silu0_fp = Fp::from_signed(luts.t_fn_out[T_FN_SILU_OFFSET + 65536U]);
        for (const auto& run : desc->idle_swiglu_runs) {
            const size_t off = static_cast<size_t>(run.start) * td;
            const size_t cnt = static_cast<size_t>(run.count) * td;
            fill_table_const(T1_U_GATE, off, cnt, 0ULL, stream);
            fill_table_const(T1_V_UP, off, cnt, 0ULL, stream);
            fill_limb_const(U16_SWI_X_LO, off, cnt, 0ULL, stream);
            fill_table_const(T1_SWI_X_HI, off, cnt, 1ULL, stream);
            fill_table_const(T1_SWI_S_NEG, off, cnt, 0ULL, stream);
            fill_table_const(T1_SWI_S_POS, off, cnt, 0ULL, stream);
            fill_limb_const(U16_SWI_SD0, off, cnt, 0ULL, stream);
            fill_limb_const(U16_SWI_SD1, off, cnt, 0ULL, stream);
            fill_fp_dev(planes.swiglu.get() + off, cnt, silu0_fp, stream);
            fill_limb_const(U16_SWI_YLO, off, cnt, 0ULL, stream);
            fill_limb_const(U8_SWI_YHI, off, cnt, 128ULL, stream);
            fill_limb_const(U12_SWI_R, off, cnt, 2048ULL, stream);
            fill_table_const(T1_SWI_Y_S, off, cnt, 0ULL, stream);
            fill_limb_const(U16_SWI_D0, off, cnt, 0ULL, stream);
            fill_limb_const(U16_SWI_D1, off, cnt, 0ULL, stream);
            fill_limb_const(U8_SWI_D2, off, cnt, 0ULL, stream);
        }
    }
    if (prof_on) t_swiglu = ms_since(swi_t0);

    // Step 4: AttentionPool (active heads only + HBM Q_attn from T1_X + exact canonical idle fills!)
    const auto attn_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    for (const auto& run : desc->active_attn_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * td, static_cast<size_t>(run.count) * td, 1ULL,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            const auto* in = tile.input(bus.Acc_attn, i, n);
            Fp* out = tile.table(T1_ACC_ATTN, i, n);
            tile.upload();
            convert_i64_to_fp_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(in, n, out);
        });
    }
    for (const auto& run : desc->idle_attn_runs) {
        fill_table_const(T1_ACC_ATTN, static_cast<size_t>(run.start) * td,
                         static_cast<size_t>(run.count) * td, 0ULL, stream);
    }
    convert(bus.Z_attn, T1_ATTN_Z);
    for (const auto& run : desc->active_attn_runs) {
        for_tiles_range(static_cast<size_t>(run.start) * td, static_cast<size_t>(run.count) * td, td,
                        [&](Tree1PackTile& tile, size_t i, size_t n) {
            const size_t h_off = i / td;
            const size_t num_h = (n + td - 1ULL) / td;
            const auto* scale = tile.input(model.q_scale, h_off, num_h);
            const auto* o = tile.input(bus.O_attn, i, n);
            const auto* rem = tile.input(bus.rem_attn, i, n);
            const auto* z = tile.input(bus.Z_attn, i / D, n / D);
            auto* q_fp = tile.table(T1_Q_ATTN, i, n);
            const AttnFeat3DevOut out{
                tile.limb(U16_ATTN_QH_YLO, i, n), tile.limb(U8_ATTN_QH_YHI, i, n), tile.limb(U12_ATTN_QH_R, i, n),
                tile.table(T1_ATTN_QH_S, i, n), tile.limb(U16_ATTN_QH_D0, i, n), tile.limb(U16_ATTN_QH_D1, i, n),
                tile.limb(U16_ATTN_OA_YLO, i, n), tile.limb(U8_ATTN_OA_YHI, i, n),
                tile.limb(U16_ATTN_RA_L0, i, n), tile.limb(U16_ATTN_RA_L1, i, n), tile.limb(U8_ATTN_RA_L2, i, n),
                tile.limb(U16_ATTN_RG_L0, i, n), tile.limb(U16_ATTN_RG_L1, i, n), tile.limb(U8_ATTN_RG_L2, i, n),
            };
            if (use_dev_x_bus) {
                const auto* src_q = tile.input(model.src_Q, h_off, num_h);
                tile.upload();
                attn_feat3_dev_x_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, i & (td - 1ULL), log2_D, log2_T, d_x_slab, src_q, scale, o, rem, z, q_fp, out, d_err);
            } else {
                const auto* q = tile.input(bus.Q_attn, i, n);
                tile.upload();
                convert_i32_to_fp_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(q, n, q_fp);
                attn_feat3_witness_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, log2_D, log2_T, q, scale, o, rem, z, out, d_err);
            }
        });
    }
    const uint64_t raw_exp_0 = static_cast<uint64_t>(luts.lookup_exp18(0));
    const uint64_t rg0 = raw_exp_0 - 1ULL;
    for (const auto& run : desc->idle_attn_runs) {
        const size_t off = static_cast<size_t>(run.start) * td;
        const size_t cnt = static_cast<size_t>(run.count) * td;
        fill_table_const(T1_Q_ATTN, off, cnt, 0ULL, stream);
        fill_table_const(T1_ATTN_QH_S, off, cnt, 0ULL, stream);
        fill_limb_const(U16_ATTN_QH_YLO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_ATTN_QH_YHI, off, cnt, 128ULL, stream);
        fill_limb_const(U12_ATTN_QH_R, off, cnt, 2048ULL, stream);
        fill_limb_const(U16_ATTN_QH_D0, off, cnt, 0ULL, stream);
        fill_limb_const(U16_ATTN_QH_D1, off, cnt, 0ULL, stream);
        fill_limb_const(U16_ATTN_OA_YLO, off, cnt, 0ULL, stream);
        fill_limb_const(U8_ATTN_OA_YHI, off, cnt, 128ULL, stream);
        fill_limb_const(U16_ATTN_RA_L0, off, cnt, raw_exp_0 & 0xFFFFULL, stream);
        fill_limb_const(U16_ATTN_RA_L1, off, cnt, (raw_exp_0 >> 16U) & 0xFFFFULL, stream);
        fill_limb_const(U8_ATTN_RA_L2, off, cnt, (raw_exp_0 >> 32U) & 0xFFULL, stream);
        fill_limb_const(U16_ATTN_RG_L0, off, cnt, rg0 & 0xFFFFULL, stream);
        fill_limb_const(U16_ATTN_RG_L1, off, cnt, (rg0 >> 16U) & 0xFFFFULL, stream);
        fill_limb_const(U8_ATTN_RG_L2, off, cnt, (rg0 >> 32U) & 0xFFULL, stream);
    }

    if (tri_per_head <= (1ULL << 16U)) {
        for (const auto& run : desc->active_attn_runs) {
            for_tiles_range(static_cast<size_t>(run.start) * tri_per_head,
                            static_cast<size_t>(run.count) * tri_per_head, tri_per_head,
                            [&](Tree1PackTile& tile, size_t i, size_t n) {
                const size_t d = i / T, nd = n / T;
                const size_t row = 2ULL * d, nr = 2ULL * nd;
                const size_t src = 2ULL * i, ns = 2ULL * n;
                const AttnTriDevIn in{
                    tile.input(bus.M_win, src, ns), tile.input(bus.d_in, src, ns), tile.input(bus.d_out, src, ns),
                    tile.input(bus.b_big, src, ns), tile.input(bus.u_idx, src, ns), tile.input(bus.raw_exp, src, ns),
                    tile.input(bus.E_attn, src, ns), tile.input(bus.S_qk, src, ns), tile.input(bus.u_diff, src, ns),
                    tile.input(bus.r_qk, src, ns), tile.input(bus.d_big, src, ns),
                };
                const auto* jp = tile.input(bus.j_peak, row, nr);
                const auto* mmax = tile.input(bus.m_max, row, nr);
                auto* jp_fp = tile.table(T1_ATTN_JPEAK, row, nr);
                auto* mmax_fp = tile.table(T1_ATTN_MMAX, row, nr);
                auto* mmax_lo = planes.attn_tri.get() + tri_per_head + d;
                auto* mmax_rev = mmax_lo + hth;
                auto* mmax_hi = planes.attn_diag.get() + d;
                const AttnTriDevOut tri{
                    tile.table(T1_ATTN_MWIN, i, n), tile.table(T1_ATTN_SQK, i, n), tile.table(T1_ATTN_UDIFF, i, n),
                    tile.table(T1_ATTN_BBIG, i, n), tile.table(T1_ATTN_E_TRI, i, n),
                    tile.limb(U16_ATTN_DIN_L0, i, n), tile.limb(U8_ATTN_DIN_L1, i, n),
                    tile.limb(U16_ATTN_DOUT_L0, i, n), tile.limb(U8_ATTN_DOUT_L1, i, n),
                    tile.limb(U16_ATTN_SQK_L0, i, n), tile.limb(U16_ATTN_SQK_L1, i, n), tile.limb(U16_ATTN_SQK_L2, i, n),
                    tile.limb(U12_ATTN_R_QK, i, n), tile.limb(U16_ATTN_UIDX, i, n),
                    nullptr, planes.attn_tri.get() + tri_per_head + 2ULL * hth + i,
                    tile.limb(U16_ATTN_DBIG_L0, i, n), tile.limb(U16_ATTN_DBIG_L1, i, n), tile.limb(U16_ATTN_DBIG_L2, i, n),
                };
                const AttnDiagDevOut diag{
                    tile.table(T1_ATTN_SQK_DIAG, d, nd), tile.table(T1_ATTN_BBIG_DIAG, d, nd), tile.table(T1_ATTN_E_DIAG, d, nd),
                    tile.limb(U16_ATTN_SQKD_L0, d, nd), tile.limb(U16_ATTN_SQKD_L1, d, nd), tile.limb(U16_ATTN_SQKD_L2, d, nd),
                    tile.limb(U12_ATTN_R_QK_DIAG, d, nd), tile.limb(U16_ATTN_UIDX_D, d, nd),
                    nullptr, mmax_hi + hth,
                    tile.limb(U16_ATTN_DBIGD_L0, d, nd), tile.limb(U16_ATTN_DBIGD_L1, d, nd), tile.limb(U16_ATTN_DBIGD_L2, d, nd),
                };
                auto* bpk_tri = tile.table(T1_ATTN_BPK_TRI, row, nr);
                auto* apk = tile.table(T1_ATTN_APK, row, nr);
                auto* bpk = tile.table(T1_ATTN_BPK, row, nr);
                auto* dpk0 = tile.limb(U16_ATTN_DPK_L0, row, nr);
                auto* dpk1 = tile.limb(U8_ATTN_DPK_L1, row, nr);
                auto* m_peak = tile.table(T1_M_ATTN_PEAK, i, n);
                tile.upload();
                attn_tri_fold_witness_kernel<<<tree1_grid(n), kTree1Block, 0, tile.stream>>>(
                    n, T, log2_T, log2_Th, in, tri, d_err);
                attn_diag_witness_kernel<<<tree1_grid(nd), kTree1Block, 0, tile.stream>>>(
                    nd, Th, log2_T, log2_Th, in.s_qk, in.b_big, in.e_attn, in.r_qk, in.u_idx,
                    in.raw_exp, in.d_big, diag, d_err);
                check_cuda(cudaMemsetAsync(m_peak, 0, n * sizeof(Fp), tile.stream), "tree1 peak multiplicity clear");
                attn_peak_route_witness_kernel<<<tree1_grid(nr), kTree1Block, 0, tile.stream>>>(
                    nr, T, Th, log2_T, log2_Th, jp, bpk_tri, apk, bpk, dpk0, dpk1,
                    reinterpret_cast<unsigned long long*>(m_peak), d_err);
                convert_u32_to_fp_kernel<<<tree1_grid(nr), kTree1Block, 0, tile.stream>>>(jp, nr, jp_fp);
                convert_i64_to_fp_kernel<<<tree1_grid(nr), kTree1Block, 0, tile.stream>>>(mmax, nr, mmax_fp);
                tree1_attn_mmax_kernel<<<tree1_grid(nd), kTree1Block, 0, tile.stream>>>(
                    nd, T, log2_Th, mmax, mmax_lo, mmax_rev, mmax_hi);
            });
        }
    } else {
        // Sub-head a-striping for T >= 512 (active heads only!)
        const uint32_t a_chunk = std::min<uint32_t>(
            Th, std::max<uint32_t>(1U, static_cast<uint32_t>((1ULL << 16U) / T)));
        const size_t tt = static_cast<size_t>(T) * T;
        for (uint32_t h : desc->active_attn_ids) {
            const size_t head_src_base = static_cast<size_t>(h) * tt;
            const size_t head_tri_base = static_cast<size_t>(h) * tri_per_head;
            const size_t head_diag_base = static_cast<size_t>(h) * Th;
            const size_t head_row_base = static_cast<size_t>(h) * T;
            for (uint32_t a0 = 0U; a0 < Th; a0 += a_chunk) {
                const uint32_t ac = std::min<uint32_t>(a_chunk, Th - a0);
                if (!tiles[slot].has_room()) {
                    tiles[slot].submit(d_counts, d_err);
                    slot ^= 1U;
                    tiles[slot].drain();
                }
                auto& tile = tiles[slot];
                const size_t n_tri = static_cast<size_t>(ac) * T;
                const size_t tri_off = head_tri_base + static_cast<size_t>(a0) * T;
                const size_t diag_off = head_diag_base + a0;
                const size_t row_lo_off = head_row_base + a0;
                const size_t row_hi_off = head_row_base + (T - a0 - ac);
                const size_t src_lo_off = head_src_base + static_cast<size_t>(a0) * T;
                const size_t src_hi_off = head_src_base + static_cast<size_t>(T - a0 - ac) * T;

                const AttnTriDevIn in_lo{
                    tile.input(bus.M_win, src_lo_off, n_tri), tile.input(bus.d_in, src_lo_off, n_tri),
                    tile.input(bus.d_out, src_lo_off, n_tri), tile.input(bus.b_big, src_lo_off, n_tri),
                    tile.input(bus.u_idx, src_lo_off, n_tri), tile.input(bus.raw_exp, src_lo_off, n_tri),
                    tile.input(bus.E_attn, src_lo_off, n_tri), tile.input(bus.S_qk, src_lo_off, n_tri),
                    tile.input(bus.u_diff, src_lo_off, n_tri), tile.input(bus.r_qk, src_lo_off, n_tri),
                    tile.input(bus.d_big, src_lo_off, n_tri),
                };
                const AttnTriDevIn in_hi{
                    tile.input(bus.M_win, src_hi_off, n_tri), tile.input(bus.d_in, src_hi_off, n_tri),
                    tile.input(bus.d_out, src_hi_off, n_tri), tile.input(bus.b_big, src_hi_off, n_tri),
                    tile.input(bus.u_idx, src_hi_off, n_tri), tile.input(bus.raw_exp, src_hi_off, n_tri),
                    tile.input(bus.E_attn, src_hi_off, n_tri), tile.input(bus.S_qk, src_hi_off, n_tri),
                    tile.input(bus.u_diff, src_hi_off, n_tri), tile.input(bus.r_qk, src_hi_off, n_tri),
                    tile.input(bus.d_big, src_hi_off, n_tri),
                };

                auto gather_diag = [&](const auto& vec) {
                    using ElemT = typename std::decay_t<decltype(vec)>::value_type;
                    return tile.gather<ElemT>(ac, [&](ElemT* dst) {
                        for (uint32_t r = 0U; r < ac; ++r) {
                            const size_t t_orig = static_cast<size_t>(Th + a0 + r);
                            dst[r] = vec[head_src_base + t_orig * T + t_orig];
                        }
                    });
                };
                const int64_t* diag_sqk = gather_diag(bus.S_qk);
                const uint32_t* diag_bbig = gather_diag(bus.b_big);
                const uint32_t* diag_e = gather_diag(bus.E_attn);
                const int64_t* diag_rqk = gather_diag(bus.r_qk);
                const uint32_t* diag_uidx = gather_diag(bus.u_idx);
                const uint32_t* diag_rexp = gather_diag(bus.raw_exp);
                const int64_t* diag_dbig = gather_diag(bus.d_big);

                const auto* jp_lo = tile.input(bus.j_peak, row_lo_off, ac);
                const auto* jp_hi = tile.input(bus.j_peak, row_hi_off, ac);
                const auto* mmax_lo_in = tile.input(bus.m_max, row_lo_off, ac);
                const auto* mmax_hi_in = tile.input(bus.m_max, row_hi_off, ac);
                const auto* mmax_diag_in = tile.input(bus.m_max, head_row_base + Th + a0, ac);

                auto* jp_lo_fp = tile.table(T1_ATTN_JPEAK, row_lo_off, ac);
                auto* jp_hi_fp = tile.table(T1_ATTN_JPEAK, row_hi_off, ac);
                auto* mmax_lo_fp = tile.table(T1_ATTN_MMAX, row_lo_off, ac);
                auto* mmax_hi_fp = tile.table(T1_ATTN_MMAX, row_hi_off, ac);
                auto* mmax_lo_p = planes.attn_tri.get() + tri_per_head + diag_off;
                auto* mmax_rev_p = mmax_lo_p + hth;
                auto* mmax_hi_p = planes.attn_diag.get() + diag_off;

                const AttnTriDevOut tri{
                    tile.table(T1_ATTN_MWIN, tri_off, n_tri), tile.table(T1_ATTN_SQK, tri_off, n_tri),
                    tile.table(T1_ATTN_UDIFF, tri_off, n_tri), tile.table(T1_ATTN_BBIG, tri_off, n_tri),
                    tile.table(T1_ATTN_E_TRI, tri_off, n_tri),
                    tile.limb(U16_ATTN_DIN_L0, tri_off, n_tri), tile.limb(U8_ATTN_DIN_L1, tri_off, n_tri),
                    tile.limb(U16_ATTN_DOUT_L0, tri_off, n_tri), tile.limb(U8_ATTN_DOUT_L1, tri_off, n_tri),
                    tile.limb(U16_ATTN_SQK_L0, tri_off, n_tri), tile.limb(U16_ATTN_SQK_L1, tri_off, n_tri),
                    tile.limb(U16_ATTN_SQK_L2, tri_off, n_tri), tile.limb(U12_ATTN_R_QK, tri_off, n_tri),
                    tile.limb(U16_ATTN_UIDX, tri_off, n_tri),
                    nullptr, planes.attn_tri.get() + tri_per_head + 2ULL * hth + tri_off,
                    tile.limb(U16_ATTN_DBIG_L0, tri_off, n_tri), tile.limb(U16_ATTN_DBIG_L1, tri_off, n_tri),
                    tile.limb(U16_ATTN_DBIG_L2, tri_off, n_tri),
                };
                const AttnDiagDevOut diag{
                    tile.table(T1_ATTN_SQK_DIAG, diag_off, ac), tile.table(T1_ATTN_BBIG_DIAG, diag_off, ac),
                    tile.table(T1_ATTN_E_DIAG, diag_off, ac),
                    tile.limb(U16_ATTN_SQKD_L0, diag_off, ac), tile.limb(U16_ATTN_SQKD_L1, diag_off, ac),
                    tile.limb(U16_ATTN_SQKD_L2, diag_off, ac), tile.limb(U12_ATTN_R_QK_DIAG, diag_off, ac),
                    tile.limb(U16_ATTN_UIDX_D, diag_off, ac), nullptr, mmax_hi_p + hth,
                    tile.limb(U16_ATTN_DBIGD_L0, diag_off, ac), tile.limb(U16_ATTN_DBIGD_L1, diag_off, ac),
                    tile.limb(U16_ATTN_DBIGD_L2, diag_off, ac),
                };
                auto* bpk_tri_lo = tile.table(T1_ATTN_BPK_TRI, row_lo_off, ac);
                auto* apk_lo = tile.table(T1_ATTN_APK, row_lo_off, ac);
                auto* bpk_lo = tile.table(T1_ATTN_BPK, row_lo_off, ac);
                auto* dpk0_lo = tile.limb(U16_ATTN_DPK_L0, row_lo_off, ac);
                auto* dpk1_lo = tile.limb(U8_ATTN_DPK_L1, row_lo_off, ac);
                auto* bpk_tri_hi = tile.table(T1_ATTN_BPK_TRI, row_hi_off, ac);
                auto* apk_hi = tile.table(T1_ATTN_APK, row_hi_off, ac);
                auto* bpk_hi = tile.table(T1_ATTN_BPK, row_hi_off, ac);
                auto* dpk0_hi = tile.limb(U16_ATTN_DPK_L0, row_hi_off, ac);
                auto* dpk1_hi = tile.limb(U8_ATTN_DPK_L1, row_hi_off, ac);
                auto* m_peak = tile.table(T1_M_ATTN_PEAK, tri_off, n_tri);

                tile.upload();
                attn_tri_fold_subhead_kernel<<<tree1_grid(n_tri), kTree1Block, 0, tile.stream>>>(
                    n_tri, T, log2_T, a0, ac, in_lo, in_hi, tri, d_err);
                attn_diag_subhead_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(
                    ac, diag_sqk, diag_bbig, diag_e, diag_rqk, diag_uidx, diag_rexp, diag_dbig, diag, d_err);
                check_cuda(cudaMemsetAsync(m_peak, 0, n_tri * sizeof(Fp), tile.stream),
                           "tree1 subhead peak multiplicity clear");
                attn_peak_route_subhead_kernel<<<tree1_grid(2ULL * ac), kTree1Block, 0, tile.stream>>>(
                    T, log2_T, a0, ac, jp_lo, jp_hi,
                    bpk_tri_lo, apk_lo, bpk_lo, dpk0_lo, dpk1_lo,
                    bpk_tri_hi, apk_hi, bpk_hi, dpk0_hi, dpk1_hi,
                    reinterpret_cast<unsigned long long*>(m_peak), d_err);
                convert_u32_to_fp_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(jp_lo, ac, jp_lo_fp);
                convert_u32_to_fp_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(jp_hi, ac, jp_hi_fp);
                convert_i64_to_fp_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(mmax_lo_in, ac, mmax_lo_fp);
                convert_i64_to_fp_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(mmax_hi_in, ac, mmax_hi_fp);
                tree1_attn_mmax_subhead_kernel<<<tree1_grid(ac), kTree1Block, 0, tile.stream>>>(
                    ac, mmax_lo_in, mmax_hi_in, mmax_diag_in, mmax_lo_p, mmax_rev_p, mmax_hi_p);
                tile.finish_tile();
            }
        }
    }
    // Fill idle attention heads (Tri, Diag, Row, Peak, Mmax, Fn planes) directly in native codecs (0 H2D!)
    if (!desc->idle_attn_runs.empty()) {
        const auto& sl_dout0 = plan.u16_plan.slice(U16_ATTN_DOUT_L0);
        const auto& sl_dout1 = plan.u8_plan.slice(U8_ATTN_DOUT_L1);
        const uint32_t t_dout0 = plan.t1_u16_base + sl_dout0.chunk_idx;
        const uint32_t t_dout1 = plan.t1_u8_base + sl_dout1.chunk_idx;
        const bool u8_row_idx = (T <= 256U);
        const Fp raw_exp_0_fp = Fp::from_raw_unchecked(raw_exp_0);
        auto dev_ptr_or_null = [&](uint32_t tid, size_t elem_off) -> uint8_t* {
            const auto& dest = storage[tid];
            return (dest.host_bytes == nullptr) ? (slab.get() + dest.offset + elem_off * dest.width) : nullptr;
        };
        for (const auto& run : desc->idle_attn_runs) {
            const size_t tri_off = static_cast<size_t>(run.start) * tri_per_head;
            const size_t tri_cnt = static_cast<size_t>(run.count) * tri_per_head;
            const size_t diag_off = static_cast<size_t>(run.start) * Th;
            const size_t diag_cnt = static_cast<size_t>(run.count) * Th;
            const size_t row_off = static_cast<size_t>(run.start) * T;
            const size_t row_cnt = static_cast<size_t>(run.count) * T;

            // Constant Tri tables
            fill_table_const(T1_ATTN_SQK, tri_off, tri_cnt, 0ULL, stream);
            fill_table_const(T1_ATTN_UDIFF, tri_off, tri_cnt, 0ULL, stream);
            fill_table_const(T1_ATTN_BBIG, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DIN_L0, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U8_ATTN_DIN_L1, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_SQK_L0, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_SQK_L1, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_SQK_L2, tri_off, tri_cnt, 32768ULL, stream);
            fill_limb_const(U12_ATTN_R_QK, tri_off, tri_cnt, 2048ULL, stream);
            fill_limb_const(U16_ATTN_UIDX, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIG_L0, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIG_L1, tri_off, tri_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIG_L2, tri_off, tri_cnt, 0ULL, stream);

            // Non-constant Tri tables (GPU + host fallback for any host-resident segment)
            uint8_t* d_mwin = dev_ptr_or_null(T1_ATTN_MWIN, tri_off);
            auto* d_etri = reinterpret_cast<uint32_t*>(dev_ptr_or_null(T1_ATTN_E_TRI, tri_off));
            auto* d_mpeak = reinterpret_cast<uint32_t*>(dev_ptr_or_null(T1_M_ATTN_PEAK, tri_off));
            auto* d_dout0 = reinterpret_cast<uint16_t*>(dev_ptr_or_null(t_dout0, sl_dout0.offset + tri_off));
            uint8_t* d_dout1 = dev_ptr_or_null(t_dout1, sl_dout1.offset + tri_off);
            if (d_mwin || d_etri || d_mpeak || d_dout0 || d_dout1) {
                tree1_attn_idle_tri_kernel<<<tree1_grid(tri_cnt), kTree1Block, 0, stream>>>(
                    tri_cnt, T, log2_T, log2_Th, static_cast<uint32_t>(raw_exp_0),
                    d_mwin, d_etri, d_mpeak, d_dout0, d_dout1);
            }
            if (!d_mwin || !d_etri || !d_mpeak || !d_dout0 || !d_dout1) {
                uint8_t* h_mwin = storage[T1_ATTN_MWIN].host_bytes ? (storage[T1_ATTN_MWIN].host_bytes + tri_off) : nullptr;
                uint32_t* h_etri = storage[T1_ATTN_E_TRI].host_bytes
                    ? (reinterpret_cast<uint32_t*>(storage[T1_ATTN_E_TRI].host_bytes) + tri_off) : nullptr;
                uint32_t* h_mpeak = storage[T1_M_ATTN_PEAK].host_bytes
                    ? (reinterpret_cast<uint32_t*>(storage[T1_M_ATTN_PEAK].host_bytes) + tri_off) : nullptr;
                uint16_t* h_dout0 = storage[t_dout0].host_bytes
                    ? (reinterpret_cast<uint16_t*>(storage[t_dout0].host_bytes) + sl_dout0.offset + tri_off) : nullptr;
                uint8_t* h_dout1 = storage[t_dout1].host_bytes
                    ? (storage[t_dout1].host_bytes + sl_dout1.offset + tri_off) : nullptr;
                for (size_t idx = 0ULL; idx < tri_cnt; ++idx) {
                    const uint32_t b = static_cast<uint32_t>(idx & (static_cast<size_t>(T) - 1ULL));
                    const uint32_t a = static_cast<uint32_t>((idx >> log2_T) & ((size_t{1} << log2_Th) - 1ULL));
                    const bool eq = (a == b);
                    const uint32_t dout = eq ? 0U : ((a > b ? (a - b) : (b - a)) - 1U);
                    if (h_mwin) h_mwin[idx] = eq ? uint8_t{1} : uint8_t{0};
                    if (h_etri) h_etri[idx] = eq ? static_cast<uint32_t>(raw_exp_0) : 0U;
                    if (h_mpeak) h_mpeak[idx] = eq ? 1U : 0U;
                    if (h_dout0) h_dout0[idx] = static_cast<uint16_t>(dout & 0xFFFFU);
                    if (h_dout1) h_dout1[idx] = static_cast<uint8_t>((dout >> 16U) & 0xFFU);
                }
            }

            // Diag tables
            fill_table_const(T1_ATTN_SQK_DIAG, diag_off, diag_cnt, 0ULL, stream);
            fill_table_const(T1_ATTN_BBIG_DIAG, diag_off, diag_cnt, 0ULL, stream);
            fill_table_const(T1_ATTN_E_DIAG, diag_off, diag_cnt, raw_exp_0, stream);
            fill_limb_const(U16_ATTN_SQKD_L0, diag_off, diag_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_SQKD_L1, diag_off, diag_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_SQKD_L2, diag_off, diag_cnt, 32768ULL, stream);
            fill_limb_const(U12_ATTN_R_QK_DIAG, diag_off, diag_cnt, 2048ULL, stream);
            fill_limb_const(U16_ATTN_UIDX_D, diag_off, diag_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIGD_L0, diag_off, diag_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIGD_L1, diag_off, diag_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DBIGD_L2, diag_off, diag_cnt, 0ULL, stream);

            // Row tables
            fill_table_const(T1_ATTN_MMAX, row_off, row_cnt, 0ULL, stream);
            fill_limb_const(U16_ATTN_DPK_L0, row_off, row_cnt, 0ULL, stream);
            fill_limb_const(U8_ATTN_DPK_L1, row_off, row_cnt, 0ULL, stream);
            uint8_t* d_jp = dev_ptr_or_null(T1_ATTN_JPEAK, row_off);
            uint8_t* d_bpkt = dev_ptr_or_null(T1_ATTN_BPK_TRI, row_off);
            uint8_t* d_apk = dev_ptr_or_null(T1_ATTN_APK, row_off);
            uint8_t* d_bpk = dev_ptr_or_null(T1_ATTN_BPK, row_off);
            if (d_jp || d_bpkt || d_apk || d_bpk) {
                tree1_attn_idle_row_kernel<<<tree1_grid(row_cnt), kTree1Block, 0, stream>>>(
                    row_cnt, T, Th, u8_row_idx, d_jp, d_bpkt, d_apk, d_bpk);
            }
            if (!d_jp || !d_bpkt || !d_apk || !d_bpk) {
                uint8_t* h_jp = storage[T1_ATTN_JPEAK].host_bytes
                    ? (storage[T1_ATTN_JPEAK].host_bytes + row_off * storage[T1_ATTN_JPEAK].width) : nullptr;
                uint8_t* h_bpkt = storage[T1_ATTN_BPK_TRI].host_bytes
                    ? (storage[T1_ATTN_BPK_TRI].host_bytes + row_off) : nullptr;
                uint8_t* h_apk = storage[T1_ATTN_APK].host_bytes
                    ? (storage[T1_ATTN_APK].host_bytes + row_off * storage[T1_ATTN_APK].width) : nullptr;
                uint8_t* h_bpk = storage[T1_ATTN_BPK].host_bytes
                    ? (storage[T1_ATTN_BPK].host_bytes + row_off * storage[T1_ATTN_BPK].width) : nullptr;
                for (size_t idx = 0ULL; idx < row_cnt; ++idx) {
                    const uint32_t t = static_cast<uint32_t>(idx & (static_cast<size_t>(T) - 1ULL));
                    const bool lo = (t < Th);
                    const uint32_t tv = lo ? t : 0U;
                    if (h_bpkt) h_bpkt[idx] = lo ? uint8_t{1} : uint8_t{0};
                    if (u8_row_idx) {
                        if (h_jp) h_jp[idx] = static_cast<uint8_t>(t);
                        if (h_apk) h_apk[idx] = static_cast<uint8_t>(tv);
                        if (h_bpk) h_bpk[idx] = static_cast<uint8_t>(tv);
                    } else {
                        if (h_jp) reinterpret_cast<uint16_t*>(h_jp)[idx] = static_cast<uint16_t>(t);
                        if (h_apk) reinterpret_cast<uint16_t*>(h_apk)[idx] = static_cast<uint16_t>(tv);
                        if (h_bpk) reinterpret_cast<uint16_t*>(h_bpk)[idx] = static_cast<uint16_t>(tv);
                    }
                }
            }

            // Fn planes for ZC[15] & ZC[16]
            Fp* mmax_lo = planes.attn_tri.get() + tri_per_head + diag_off;
            fill_fp_dev(mmax_lo, diag_cnt, Fp::zero(), stream);
            fill_fp_dev(mmax_lo + hth, diag_cnt, Fp::zero(), stream);
            fill_fp_dev(planes.attn_tri.get() + tri_per_head + 2ULL * hth + tri_off, tri_cnt, raw_exp_0_fp, stream);
            fill_fp_dev(planes.attn_diag.get() + diag_off, diag_cnt, Fp::zero(), stream);
            fill_fp_dev(planes.attn_diag.get() + hth + diag_off, diag_cnt, raw_exp_0_fp, stream);
        }
    }

    if (prof_on) t_attn = ms_since(attn_t0);

    const auto hist_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    for (size_t kind = 0U; kind < 3U; ++kind) {
        range_tally[kind].cells += desc->idle_range_cells[kind];
    }
    auto slack = [&](const FlatPackPlan& ranges, size_t kind) {
        uint64_t unused = 0, used = 0;
        for (size_t c = 0; c < ranges.num_chunks(); ++c) {
            unused += ranges.chunk_lens[c] - ranges.chunk_used[c];
            used += ranges.chunk_used[c];
        }
        ARCHZKP_CHECK(range_tally[kind].cells == used);
        return unused;
    };
    const uint64_t pad16 = slack(plan.u16_plan, 0U), pad12 = slack(plan.u12_plan, 1U), pad8 = slack(plan.u8_plan, 2U);
    tiles[slot].submit(d_counts, d_err);
    for (auto& tile : tiles) tile.drain();
    auto& last = tiles[0];
    tree1_reduce_histogram_kernel<<<tree1_grid(kTree1Bins * kTree1HistShards), kTree1Block, 0, stream>>>(
        d_counts, d_base_counts, d_sums, pad16, pad12, pad8);
    Fp* out = last.table(T1_M_U16, 0ULL, T_U16_SIZE);
    tree1_finalize_histogram_kernel<<<tree1_grid(T_U16_SIZE), kTree1Block, 0, stream>>>(d_sums, out);
    last.finish_tile();
    if (prof_on) t_hist = ms_since(hist_t0);

    // Populate T1_M_EMB via zero + O(B_emb_max * T) sparse scatter (avoids 256 MiB host alloc/zero/H2D/munmap!)
    // Keep emb_idx alive across async H2D until after last.drain().
    const auto mult_t0 = prof_on ? now_tp() : std::chrono::steady_clock::time_point{};
    std::vector<uint32_t> emb_idx;
    {
        const auto& m_emb_tbl = storage[T1_M_EMB];
        if (m_emb_tbl.count != 0ULL) {
            const size_t n_inc = n_emb_inc;
            ARCHZKP_CHECK(m_emb_tbl.count <= static_cast<size_t>(UINT32_MAX));
            if (m_emb_tbl.host_bytes == nullptr) {
                emb_idx.resize(n_inc);
                for (uint32_t u = 0U; u < tier.B_emb_max; ++u) {
                    for (uint32_t t = 0U; t < T; ++t) {
                        const uint32_t we = bus.wid_emb[static_cast<size_t>(u) * T + t];
                        const uint32_t rt = bus.r_tok[t];
                        emb_idx[static_cast<size_t>(u) * T + t] =
                            static_cast<uint32_t>(static_cast<size_t>(we) * D + rt);
                    }
                }
                check_cuda(cudaMemsetAsync(slab.get() + m_emb_tbl.offset, 0,
                                           m_emb_tbl.count * sizeof(uint32_t), stream),
                           "tree1 m_emb clear");
                if (n_inc != 0ULL) {
                    check_cuda(cudaMemcpyAsync(d_emb_idx, emb_idx.data(),
                                               n_inc * sizeof(uint32_t), cudaMemcpyHostToDevice, stream),
                               "tree1 m_emb sparse H2D");
                    tree1_scatter_inc_u32_kernel<<<tree1_grid(n_inc), kTree1Block, 0, stream>>>(
                        reinterpret_cast<uint32_t*>(slab.get() + m_emb_tbl.offset), d_emb_idx, n_inc);
                    check_cuda(cudaGetLastError(), "tree1 m_emb sparse scatter");
                }
            } else {
                auto* h_emb = reinterpret_cast<uint32_t*>(m_emb_tbl.host_bytes);
                std::memset(h_emb, 0, m_emb_tbl.count * sizeof(uint32_t));
                for (uint32_t u = 0U; u < tier.B_emb_max; ++u) {
                    for (uint32_t t = 0U; t < T; ++t) {
                        const uint32_t we = bus.wid_emb[static_cast<size_t>(u) * T + t];
                        const uint32_t rt = bus.r_tok[t];
                        h_emb[static_cast<size_t>(we) * D + rt] += 1U;
                    }
                }
            }
        }
    }
    // Populate the 5 model-static multiplicity tables directly from cached PoolsModelDescriptors!
    const std::array<std::pair<uint32_t, std::span<const uint32_t>>, 5> static_mults = {{
        {T1_M_LIN_SRC_X, desc->base_m_lin_src_x},
        {T1_M_LIN_WID, desc->base_m_lin_wid},
        {T1_M_LIN_SLOT, desc->base_m_lin_slot},
        {T1_M_NORM_GRP, desc->base_m_norm_grp},
        {T1_M_BUS_READS, desc->base_m_bus_reads},
    }};
    for (const auto& [tid, vals] : static_mults) {
        const auto& table = storage[tid];
        if (table.count == 0ULL) continue;
        ARCHZKP_CHECK(vals.size() == table.count);
        const size_t bytes = table.count * sizeof(uint32_t);
        if (table.host_bytes == nullptr) {
            check_cuda(cudaMemcpyAsync(slab.get() + table.offset, vals.data(), bytes,
                                       cudaMemcpyHostToDevice, stream), "tree1 static multiplicities H2D");
        } else {
            std::memcpy(table.host_bytes, vals.data(), bytes);
        }
    }
    last.submit(d_counts, d_err);
    last.drain();
    check_cuda(cudaMemcpy(&err, d_err, sizeof(err), cudaMemcpyDeviceToHost), "tree1 pack status");
    guard.active = false;
    ARCHZKP_CHECK(err == 0U);
    if (prof_on) {
        t_mult = ms_since(mult_t0);
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] tree1_pack_detail pass0=%.3f emb_greedy=%.3f linear=%.3f norm=%.3f "
                     "rope=%.3f swiglu=%.3f attn=%.3f hist=%.3f mult_sync=%.3f (dev_x=%d stream_native=%d)\n",
                     t_pass0, t_emb_greedy, t_linear, t_norm, t_rope, t_swiglu, t_attn, t_hist, t_mult,
                     use_dev_x_bus ? 1 : 0, stream_native ? 1 : 0);
    }

    std::vector<CompactFpRowSource::Segment> segments;
    segments.reserve(storage.size());
    for (size_t i = 0; i < storage.size(); ++i) {
        const auto& table = storage[i];
        if (table.count == 0) continue;
        const size_t offset = plan.jagged_t1.slices[i].start_offset;
        if (table.host_bytes == nullptr) {
            segments.push_back({offset, table.count, table.codec, {}, slab.get() + table.offset, slab});
        } else {
            segments.push_back({offset, table.count, table.codec, {table.host_bytes, table.count * table.width}});
        }
    }
    auto packed = std::make_shared<CompactFpRowSource>(
        layout.m_rows, layout.k_data, std::move(segments), std::move(host_owners));
    source = std::move(packed);
    fn_planes = std::move(planes);
    logits_out = std::move(logits);
    return true;
}

bool cuda_pack_tree1(const StaticModelBundle& model,
                     const TokenizerSpec& tok,
                     const BatchWitnessBus& bus,
                     const OnlinePoolPlan& plan,
                     uint32_t prompt_len,
                     uint32_t response_len,
                     std::span<Fp> host_matrix,
                     std::vector<int32_t>& logits,
                     std::shared_ptr<void>& device_matrix,
                     GpuTree1FnPlanes& fn_planes) {
    ARCHZKP_CHECK(host_matrix.size() == plan.tree1_layout.m_rows * plan.tree1_layout.k_data);
    std::shared_ptr<const CompactFpRowSource> source;
    if (!cuda_pack_tree1_compact(model, tok, bus, plan, prompt_len, response_len, logits, source, fn_planes)) {
        return false;
    }
    constexpr size_t kReadCells = 1ULL << 21U;
    for (size_t off = 0; off < host_matrix.size(); off += kReadCells) {
        source->read_fp(off, host_matrix.subspan(off, std::min(kReadCells, host_matrix.size() - off)));
    }
    device_matrix.reset();
    return true;
}

void cuda_pools_release_scratch() noexcept {
    if (pools_arena_flag().load(std::memory_order_relaxed)) {
        pools_ctx().sync_streams();
        return;
    }
    pools_ctx().release();
}

void cuda_pools_release_device_scratch() noexcept {
    pools_ctx().release_device_scratch();
}

void cuda_set_pools_arena_enabled(bool enabled) noexcept {
    pools_arena_flag().store(enabled, std::memory_order_relaxed);
    if (!enabled) {
        cuda_release_pools_arena();
    }
}

bool cuda_is_pools_arena_enabled() noexcept {
    return pools_arena_flag().load(std::memory_order_relaxed);
}

void cuda_release_pools_arena() noexcept {
    pools_ctx().release();
}

GpuLinBarCache& GpuLinBarCache::operator=(GpuLinBarCache&& o) noexcept {
    if (this != &o) {
        release();
        impl = o.impl;
        o.impl = nullptr;
    }
    return *this;
}

GpuLinBarCache::~GpuLinBarCache() {
    release();
}

void GpuLinBarCache::release() noexcept {
    if (impl != nullptr) {
        delete static_cast<GpuLinBarCacheImpl*>(impl);
        impl = nullptr;
    }
}

bool GpuLinBarCache::has_x_bar() const noexcept {
    return impl != nullptr && static_cast<const GpuLinBarCacheImpl*>(impl)->d_x_bar != nullptr;
}

bool GpuLinBarCache::has_w_bar() const noexcept {
    return impl != nullptr && static_cast<const GpuLinBarCacheImpl*>(impl)->d_w_bar != nullptr;
}

bool GpuLinBarCache::has_mm_bars() const noexcept {
    return impl != nullptr && static_cast<const GpuLinBarCacheImpl*>(impl)->mm_bar_elems != 0ULL;
}

size_t cuda_pools_free_vram_bytes() noexcept {
    return cuda_query_free_vram_bytes();
}

void cuda_auth_fold_w_packed_1axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_rd) {
    if (R_cap == 0U || D == 0U) return;
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * block_bytes);
    ARCHZKP_CHECK(eq_c.size() == D);
    ARCHZKP_CHECK(out_rd.size() == static_cast<size_t>(R_cap) * D);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_imma = (D >= 32U && D <= 128U && (D & 31U) == 0U);
    std::vector<uint32_t> h_eq_imma;
    ExtField sum_eq0 = ExtField::zero();
    ExtField sum_eq1 = ExtField::zero();
    ExtField bias0 = ExtField::zero();
    if (use_imma) {
        pack_ext_eq_s8_for_imma(eq_c, {}, h_eq_imma, sum_eq0, sum_eq1);
        bias0 = sum_eq0 * Fp(1ULL << 23U);
    }

    const size_t out_per_r = static_cast<size_t>(D) * sizeof(ExtField);
    const uint32_t r_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / block_bytes));
    const uint32_t r_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_r));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, std::min<uint32_t>(r_lim_in, r_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(r_alloc) * block_bytes;
    const size_t chunk_out_b = static_cast<size_t>(r_alloc) * out_per_r;

    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t imma_eq_b = use_imma ? align256(h_eq_imma.size() * sizeof(uint32_t)) : 0ULL;
    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            imma_eq_b +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqc = ba.take<ExtField>(D);
    uint32_t* d_eq_imma = use_imma ? ba.take<uint32_t>(h_eq_imma.size()) : nullptr;
    uint8_t* d_w[2] = {ba.take<uint8_t>(chunk_in_b), ba.take<uint8_t>(chunk_in_b)};
    ExtField* d_out[2] = {ba.take<ExtField>(static_cast<size_t>(r_alloc) * D),
                          ba.take<ExtField>(static_cast<size_t>(r_alloc) * D)};

    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_fold1/H2D eq_c");
    if (use_imma) {
        check_cuda(cudaMemcpyAsync(d_eq_imma, h_eq_imma.data(), h_eq_imma.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx.streams[0]), "w_fold1/H2D eq_imma");
    }
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "w_fold1/sync eq_c");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    bool pending[2] = {false, false};
    uint32_t pend_r0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "w_fold1/evSync");
        if (use_pinned) {
            parallel_host_memcpy_omp(out_rd.data() + static_cast<size_t>(pend_r0[slot]) * D,
                                     ctx.h_pin_out0[slot],
                                     static_cast<size_t>(pend_cnt[slot]) * out_per_r);
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        flush_slot(slot);
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        const size_t w_bytes = static_cast<size_t>(r_cnt) * block_bytes;
        const size_t total_rk = static_cast<size_t>(r_cnt) * D;
        const size_t o_bytes = total_rk * sizeof(ExtField);
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     w_packed.data() + static_cast<size_t>(r0) * block_bytes, w_bytes);
            check_cuda(cudaMemcpyAsync(d_w[slot], ctx.h_pin_in[slot], w_bytes,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "w_fold1/H2D w");
        } else {
            check_cuda(cudaMemcpyAsync(d_w[slot], w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                                       w_bytes, cudaMemcpyHostToDevice, ctx.streams[slot]), "w_fold1/H2D w");
        }
        if (use_imma) {
            static std::atomic<bool> smem_set_w1{false};
            set_max_smem_carveout_once(
                reinterpret_cast<const void*>(auth_fold_w_packed_1axis_imma_kernel<false>), smem_set_w1);
            const unsigned grid = static_cast<unsigned>((total_rk + 63ULL) / 64ULL);
            auth_fold_w_packed_1axis_imma_kernel<false><<<grid, 128U, 0, ctx.streams[slot]>>>(
                d_w[slot], nullptr, nullptr, total_rk, D, d_eq_imma, d_eqc, nullptr,
                bias0, ExtField::zero(), d_out[slot], nullptr, nullptr);
        } else {
            const unsigned grid = static_cast<unsigned>((total_rk + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
            auth_fold_w_packed_1axis_kernel<<<grid, kBlock, 0, ctx.streams[slot]>>>(
                d_w[slot], total_rk, D, d_eqc, d_out[slot]);
        }
        check_cuda(cudaGetLastError(), "w_fold1/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_out[slot], o_bytes,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "w_fold1/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_rd.data() + static_cast<size_t>(r0) * D, d_out[slot],
                                       o_bytes, cudaMemcpyDeviceToHost, ctx.streams[slot]), "w_fold1/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "w_fold1/evRec");
        pending[slot] = true;
        pend_r0[slot] = r0;
        pend_cnt[slot] = r_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

template <typename WeightT>
static bool fold_w_dual(const WeightT* weights,
                        bool device_source,
                        uint32_t R_cap,
                        uint32_t D,
                        std::span<const ExtField> eq_emb_c,
                        std::span<const ExtField> eq_mm_c,
                        std::span<ExtField> out_emb,
                        std::span<ExtField> out_mm,
                        GpuLinBarCache* retain_cache,
                        std::span<const uint32_t> first_op = {},
                        const CompactFpRowSource* compact = nullptr,
                        size_t elem_offset = 0,
                        std::span<const uint32_t> nonzero_blocks = {}) {
    if (R_cap == 0U || D == 0U) return true;
    const bool scatter_mm = !first_op.empty();
    const FoldWWorkspace work(R_cap, D, std::is_same_v<WeightT, uint8_t> ? 3ULL : sizeof(WeightT), device_source);
    const size_t in_per_row = work.in_per_row, out_per_row = work.out_per_row;
    const size_t row_elems = in_per_row / sizeof(WeightT);
    const size_t fold_elems = static_cast<size_t>(R_cap) * D;
    ARCHZKP_CHECK((weights != nullptr || compact != nullptr) && eq_emb_c.size() == D && eq_mm_c.size() == D);
    ARCHZKP_CHECK(out_emb.size() == fold_elems);
    ARCHZKP_CHECK(scatter_mm ? (first_op.size() == R_cap && out_mm.size() % D == 0ULL)
                            : out_mm.size() == fold_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    const uint32_t r_alloc = work.rows;
    const size_t chunk_in_bytes = work.input_bytes, chunk_out_bytes = work.output_bytes;
    const size_t chunk_in_elems = chunk_in_bytes / sizeof(WeightT);
    const size_t chunk_out_elems = static_cast<size_t>(r_alloc) * D;
    const bool pin_in = !device_source && chunk_in_bytes <= PoolsGpuContext::kMaxPinInBytes;
    const bool pin_out = chunk_out_bytes <= PoolsGpuContext::kMaxPinOutBytes;
    ARCHZKP_CHECK(!scatter_mm || pin_out);
    ARCHZKP_CHECK(compact == nullptr || pin_in);

    const bool use_imma = std::is_same_v<WeightT, uint8_t> && D >= 32U && D <= 128U && (D & 31U) == 0U;
    const bool use_nz = !nonzero_blocks.empty() && nonzero_blocks.size() < R_cap &&
                        compact == nullptr && pin_out && (device_source || pin_in);

    std::vector<uint32_t> h_eq_imma;
    ExtField bias_emb = ExtField::zero();
    ExtField bias_mm = ExtField::zero();
    if (use_imma) {
        ExtField sum_emb = ExtField::zero();
        ExtField sum_mm = ExtField::zero();
        pack_ext_eq_s8_for_imma(eq_emb_c, eq_mm_c, h_eq_imma, sum_emb, sum_mm);
        bias_emb = sum_emb * Fp(1ULL << 23U);
        bias_mm = sum_mm * Fp(1ULL << 23U);
    }

    const size_t imma_eq_bytes = use_imma ? align256(h_eq_imma.size() * sizeof(uint32_t)) : 0ULL;
    const size_t r_list_bytes = use_nz ? 2ULL * align256(static_cast<size_t>(r_alloc) * sizeof(uint32_t)) : 0ULL;
    const size_t retain_extra_mm = use_nz ? 2ULL * align256(chunk_out_bytes) : 0ULL;

    // Complete admission and allocation before any Tree 2 output is written.
    const size_t fold_bytes = fold_elems * sizeof(ExtField);
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    DeviceBuf<ExtField> retained;
    uint8_t* scratch = nullptr;
    if (retain_cache != nullptr) {
        scratch = ctx.try_acquire_scratch(
            work.scratch_bytes(true) + imma_eq_bytes + r_list_bytes + retain_extra_mm,
            fold_bytes + kFoldWRetainHeadroom, overflow, scratch_guard);
        if (scratch != nullptr && !try_cuda_alloc(&retained.ptr, fold_bytes, "w_dual/malloc retained output")) {
            scratch_guard.reset();
            overflow.alloc(0, "w_dual/release temp scratch");
            scratch = nullptr;
        }
    }
    if (scratch == nullptr) {
        scratch = ctx.try_acquire_scratch(
            work.scratch_bytes(false) + imma_eq_bytes + r_list_bytes,
            kFoldWSafetyReserve, overflow, scratch_guard);
        if (scratch == nullptr) return false;
    }
    ExtField* d_retained = retained.get();
    std::vector<CompactFpRowSource::Segment> resident_segments[2];
    PoolsStreamSyncGuard guard{ctx};
    if (pin_in) ctx.ensure_pin_in(chunk_in_bytes);
    if (pin_out) {
        ctx.ensure_pin_out0(chunk_out_bytes);
        ctx.ensure_pin_out1(chunk_out_bytes);
    }

    BumpAlloc ba{scratch, 0ULL};
    ExtField* d_eq_emb = ba.take<ExtField>(D);
    ExtField* d_eq_mm = ba.take<ExtField>(D);
    uint32_t* d_eq_imma = use_imma ? ba.take<uint32_t>(h_eq_imma.size()) : nullptr;
    uint32_t* d_r_list[2] = {
        use_nz ? ba.take<uint32_t>(r_alloc) : nullptr,
        use_nz ? ba.take<uint32_t>(r_alloc) : nullptr,
    };
    WeightT* d_weights[2] = {ba.take<WeightT>(chunk_in_elems), ba.take<WeightT>(chunk_in_elems)};
    ExtField* d_emb[2] = {ba.take<ExtField>(chunk_out_elems), ba.take<ExtField>(chunk_out_elems)};
    const bool need_d_mm = (d_retained == nullptr) || use_nz;
    ExtField* d_mm[2] = {
        need_d_mm ? ba.take<ExtField>(chunk_out_elems) : nullptr,
        need_d_mm ? ba.take<ExtField>(chunk_out_elems) : nullptr,
    };

    const bool prof_on = pools_cuda_profile_enabled();
    const auto prof_t0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double prof_eq_zero_ms = 0.0;
    double prof_flush_ms = 0.0;

    // Partition nonzero blocks into [mm_nz | emb_only_nz] when scatter_mm is active:
    // emb_only blocks (first_op[r] * D >= out_mm.size()) never touch out_mm on host, so we skip
    // staging/D2H of d_mm for those blocks (~400 MiB saved on 8B!) while still writing d_retained for Tree 3!
    std::vector<uint32_t> ordered_nz;
    std::span<const uint32_t> nz_list = nonzero_blocks;
    uint32_t num_mm_nz = static_cast<uint32_t>(nonzero_blocks.size());
    if (use_nz && scatter_mm) {
        ordered_nz.reserve(nonzero_blocks.size());
        for (uint32_t r : nonzero_blocks) {
            if (static_cast<size_t>(first_op[r]) * D < out_mm.size()) {
                ordered_nz.push_back(r);
            }
        }
        num_mm_nz = static_cast<uint32_t>(ordered_nz.size());
        for (uint32_t r : nonzero_blocks) {
            if (static_cast<size_t>(first_op[r]) * D >= out_mm.size()) {
                ordered_nz.push_back(r);
            }
        }
        nz_list = ordered_nz;
    }

    check_cuda(cudaMemcpyAsync(d_eq_emb, eq_emb_c.data(), out_per_row,
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_dual/H2D eq_emb");
    check_cuda(cudaMemcpyAsync(d_eq_mm, eq_mm_c.data(), out_per_row,
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_dual/H2D eq_mm");
    if (use_imma) {
        check_cuda(cudaMemcpyAsync(d_eq_imma, h_eq_imma.data(), h_eq_imma.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx.streams[0]), "w_dual/H2D eq_imma");
    }
    if (use_nz && d_retained != nullptr) {
        check_cuda(cudaMemsetAsync(d_retained, 0, fold_bytes, ctx.streams[0]), "w_dual/zero retained");
    }
    // Zero ONLY guaranteed-zero weight blocks on host while GPU finishes eq H2D / retained memset.
    if (use_nz) {
        std::vector<uint8_t> nz_mask(R_cap, 0U);
        for (uint32_t r : nonzero_blocks) {
            ARCHZKP_CHECK(r < R_cap);
            nz_mask[r] = 1U;
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (R_cap >= 1024U)
#endif
        for (int64_t r = 0; r < static_cast<int64_t>(R_cap); ++r) {
            if (nz_mask[static_cast<size_t>(r)] != 0U) continue;
            std::memset(static_cast<void*>(out_emb.data() + static_cast<size_t>(r) * D), 0, out_per_row);
            if (scatter_mm) {
                const size_t dst = static_cast<size_t>(first_op[static_cast<size_t>(r)]) * D;
                if (dst < out_mm.size()) {
                    std::memset(static_cast<void*>(out_mm.data() + dst), 0, out_per_row);
                }
            } else {
                std::memset(static_cast<void*>(out_mm.data() + static_cast<size_t>(r) * D), 0, out_per_row);
            }
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "w_dual/sync eq");
    const auto prof_loop_t0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_on) {
        prof_eq_zero_ms = std::chrono::duration<double, std::milli>(prof_loop_t0 - prof_t0).count();
    }

    bool pending[2] = {false, false};
    bool pending_has_mm[2] = {true, true};
    uint32_t pending_row[2]{}, pending_count[2]{};
    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        const auto fl_t0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "w_dual/evSync");
        resident_segments[slot].clear();
        if (use_nz) {
            const uint32_t base_i = pending_row[slot];
            const uint32_t cnt = pending_count[slot];
            const bool copy_mm = pending_has_mm[slot];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 256U)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                const uint32_t r = nz_list[base_i + static_cast<uint32_t>(i)];
                const auto* src_emb = ctx.h_pin_out0[slot] + static_cast<size_t>(i) * out_per_row;
                std::memcpy(static_cast<void*>(out_emb.data() + static_cast<size_t>(r) * D), src_emb, out_per_row);
                if (copy_mm) {
                    const auto* src_mm = ctx.h_pin_out1[slot] + static_cast<size_t>(i) * out_per_row;
                    if (scatter_mm) {
                        const size_t dst = static_cast<size_t>(first_op[r]) * D;
                        if (dst < out_mm.size()) {
                            std::memcpy(static_cast<void*>(out_mm.data() + dst), src_mm, out_per_row);
                        }
                    } else {
                        std::memcpy(static_cast<void*>(out_mm.data() + static_cast<size_t>(r) * D), src_mm, out_per_row);
                    }
                }
            }
        } else if (pin_out) {
            const size_t off = static_cast<size_t>(pending_row[slot]) * D;
            const size_t bytes = static_cast<size_t>(pending_count[slot]) * out_per_row;
            parallel_host_memcpy_omp(out_emb.data() + off, ctx.h_pin_out0[slot], bytes);
            if (scatter_mm) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pending_count[slot] >= 256U)
#endif
                for (uint32_t i = 0; i < pending_count[slot]; ++i) {
                    const size_t dst = static_cast<size_t>(first_op[pending_row[slot] + i]) * D;
                    if (dst < out_mm.size()) {
                        const auto* src = ctx.h_pin_out1[slot] + static_cast<size_t>(i) * out_per_row;
                        std::memcpy(static_cast<void*>(out_mm.data() + dst), src, out_per_row);
                    }
                }
            } else {
                parallel_host_memcpy_omp(out_mm.data() + off, ctx.h_pin_out1[slot], bytes);
            }
        }
        pending[slot] = false;
        if (prof_on) {
            prof_flush_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fl_t0).count();
        }
    };

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    int slot = 0;
    const uint32_t total_blocks = use_nz ? static_cast<uint32_t>(nz_list.size()) : R_cap;
    for (uint32_t r0 = 0; r0 < total_blocks; ) {
        flush_slot(slot);
        uint32_t count = std::min(r_alloc, total_blocks - r0);
        bool chunk_has_mm = true;
        if (use_nz && scatter_mm) {
            if (r0 < num_mm_nz) {
                count = std::min(count, num_mm_nz - r0);
                chunk_has_mm = true;
            } else {
                chunk_has_mm = false;
            }
        }
        const cudaStream_t stream = ctx.streams[slot];
        const size_t elems = static_cast<size_t>(count) * D;
        const size_t out_bytes = elems * sizeof(ExtField);
        const WeightT* src = nullptr;
        const uint32_t* r_list_src = nullptr;
        const uint32_t* r_list_ret = nullptr;
        ExtField* d_mm_stage = nullptr;
        ExtField* d_mm_ret = nullptr;

        if (use_nz) {
            if (device_source || d_retained != nullptr) {
                check_cuda(cudaMemcpyAsync(d_r_list[slot], nz_list.data() + r0,
                                           static_cast<size_t>(count) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream), "w_dual/H2D r_list");
            }
            if (device_source) {
                src = weights;
                r_list_src = d_r_list[slot];
            } else {
                uint8_t* h_dst = ctx.h_pin_in[slot];
                const auto* w_bytes_base = reinterpret_cast<const uint8_t*>(weights);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 64U)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
                    const uint32_t r = nz_list[r0 + static_cast<uint32_t>(i)];
                    std::memcpy(h_dst + static_cast<size_t>(i) * in_per_row,
                                w_bytes_base + static_cast<size_t>(r) * in_per_row, in_per_row);
                }
                const size_t bytes = static_cast<size_t>(count) * in_per_row;
                check_cuda(cudaMemcpyAsync(d_weights[slot], h_dst, bytes, cudaMemcpyHostToDevice, stream),
                           "w_dual/H2D nz w");
                src = d_weights[slot];
            }
            d_mm_stage = chunk_has_mm ? d_mm[slot] : nullptr;
            d_mm_ret = d_retained;
            r_list_ret = (d_retained != nullptr) ? d_r_list[slot] : nullptr;
        } else {
            const size_t row_offset = static_cast<size_t>(r0) * row_elems;
            src = weights == nullptr ? nullptr : weights + row_offset;
            if (compact != nullptr) {
                if constexpr (std::is_same_v<WeightT, Fp>) {
                    const size_t first = elem_offset + row_offset;
                    std::span<Fp> staging(reinterpret_cast<Fp*>(ctx.h_pin_in[slot]), count * row_elems);
                    auto upload_host = [&](size_t from, size_t to) {
                        if (from == to) return;
                        const size_t offset = from - first;
                        const auto values = staging.subspan(offset, to - from);
                        compact->read_fp(from, values);
                        check_cuda(cudaMemcpyAsync(d_weights[slot] + offset, values.data(), values.size_bytes(),
                                                   cudaMemcpyHostToDevice, stream), "w_dual/H2D compact w");
                    };
                    auto& resident = resident_segments[slot];
                    {
                        const auto read = compact->lock_device_segments_in_range(first, staging.size());
                        for (const auto& seg : read.segments()) {
                            if (seg.device_bytes != nullptr) resident.push_back(seg);
                        }
                    }
                    size_t from = first;
                    for (const auto& seg : resident) {
                        const size_t begin = std::max(first, seg.offset);
                        const size_t end = std::min(first + staging.size(), seg.offset + seg.count);
                        upload_host(from, begin);
                        ARCHZKP_CHECK(cuda_decode_compact_fp_range(
                            *compact, begin, end - begin, d_weights[slot] + (begin - first), stream));
                        from = end;
                    }
                    upload_host(from, first + staging.size());
                    src = d_weights[slot];
                }
            } else if (!device_source) {
                const size_t bytes = static_cast<size_t>(count) * in_per_row;
                if (pin_in) {
                    parallel_host_memcpy_omp(ctx.h_pin_in[slot], src, bytes);
                    src = reinterpret_cast<const WeightT*>(ctx.h_pin_in[slot]);
                }
                check_cuda(cudaMemcpyAsync(d_weights[slot], src, bytes, cudaMemcpyHostToDevice, stream),
                           "w_dual/H2D w");
                src = d_weights[slot];
            }
            const size_t off = static_cast<size_t>(r0) * D;
            d_mm_stage = (d_retained != nullptr) ? (d_retained + off) : d_mm[slot];
            d_mm_ret = nullptr;
        }

        if constexpr (std::is_same_v<WeightT, uint8_t>) {
            if (use_imma) {
                static std::atomic<bool> smem_set_w2{false};
                set_max_smem_carveout_once(
                    reinterpret_cast<const void*>(auth_fold_w_packed_1axis_imma_kernel<true>), smem_set_w2);
                const unsigned grid = static_cast<unsigned>((elems + 63ULL) / 64ULL);
                auth_fold_w_packed_1axis_imma_kernel<true><<<grid, 128U, 0, stream>>>(
                    src, r_list_src, r_list_ret, elems, D, d_eq_imma, d_eq_emb, d_eq_mm,
                    bias_emb, bias_mm, d_emb[slot], d_mm_stage, d_mm_ret);
            } else if (use_nz) {
                const unsigned grid = static_cast<unsigned>((elems + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
                auth_fold_w_packed_1axis_pair_active_kernel<<<grid, kBlock, 0, stream>>>(
                    src, r_list_src, r_list_ret, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_stage, d_mm_ret);
            } else {
                const unsigned grid = static_cast<unsigned>((elems + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
                auth_fold_w_packed_1axis_pair_kernel<<<grid, kBlock, 0, stream>>>(
                    src, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_stage);
            }
        } else {
            const unsigned grid = static_cast<unsigned>((elems + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
            if (use_nz) {
                auth_fold_w_fp_1axis_pair_active_kernel<<<grid, kBlock, 0, stream>>>(
                    src, r_list_src, r_list_ret, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_stage, d_mm_ret);
            } else {
                auth_fold_w_fp_1axis_pair_kernel<<<grid, kBlock, 0, stream>>>(
                    src, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_stage);
            }
        }
        check_cuda(cudaGetLastError(), "w_dual/launch");

        const size_t off = static_cast<size_t>(r0) * D;
        void* h_emb = pin_out ? static_cast<void*>(ctx.h_pin_out0[slot]) : out_emb.data() + off;
        check_cuda(cudaMemcpyAsync(h_emb, d_emb[slot], out_bytes, cudaMemcpyDeviceToHost, stream), "w_dual/D2H emb");
        if (chunk_has_mm) {
            void* h_mm = pin_out ? static_cast<void*>(ctx.h_pin_out1[slot]) : out_mm.data() + off;
            check_cuda(cudaMemcpyAsync(h_mm, d_mm_stage, out_bytes, cudaMemcpyDeviceToHost, stream), "w_dual/D2H mm");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], stream), "w_dual/evRec");
        pending[slot] = true;
        pending_has_mm[slot] = chunk_has_mm;
        pending_row[slot] = r0;
        pending_count[slot] = count;
        slot ^= 1;
        r0 += count;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
    if (prof_on) {
        const double loop_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_loop_t0).count();
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] auth_fold_w_detail dev=%d imma=%d nz=%u/%u mm_nz=%u retain=%d "
                     "eq_zero_ms=%.3f loop_ms=%.3f flush_ms=%.3f\n",
                     device_source ? 1 : 0, use_imma ? 1 : 0,
                     use_nz ? static_cast<unsigned>(nz_list.size()) : R_cap, R_cap,
                     use_nz ? num_mm_nz : R_cap, d_retained != nullptr ? 1 : 0,
                     prof_eq_zero_ms, loop_ms, prof_flush_ms);
    }
    if (retain_cache != nullptr && (d_retained != nullptr || retain_cache->impl != nullptr)) {
        if (retain_cache->impl == nullptr) retain_cache->impl = new GpuLinBarCacheImpl();
        auto& cache = *static_cast<GpuLinBarCacheImpl*>(retain_cache->impl);
        if (cache.d_w_bar != nullptr) (void)cudaFree(cache.d_w_bar);
        cache.d_w_bar = d_retained;
        retained.ptr = nullptr;
        cache.w_R = R_cap;
        cache.w_D = D;
    }
    return true;
}

void cuda_auth_fold_w_packed_dual_1axis(std::span<const uint8_t> w_packed,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_emb_c,
                                        std::span<const ExtField> eq_mm_c,
                                        std::span<ExtField> out_emb_rd,
                                        std::span<ExtField> out_mm_rd,
                                        GpuLinBarCache* retain_mm_cache_opt) {
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * D * D * 3ULL);
    ARCHZKP_CHECK(fold_w_dual(w_packed.data(), false, R_cap, D, eq_emb_c, eq_mm_c,
                              out_emb_rd, out_mm_rd, retain_mm_cache_opt));
}

void cuda_auth_fold_w_dev_fp_dual_1axis(const Fp* d_st_w,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_emb_c,
                                        std::span<const ExtField> eq_mm_c,
                                        std::span<ExtField> out_emb_rd,
                                        std::span<ExtField> out_mm_rd,
                                        GpuLinBarCache* retain_mm_cache_opt) {
    ARCHZKP_CHECK(fold_w_dual(d_st_w, true, R_cap, D, eq_emb_c, eq_mm_c,
                              out_emb_rd, out_mm_rd, retain_mm_cache_opt));
}

void cuda_auth_fold_w_host_fp_dual_1axis(std::span<const Fp> w_fp,
                                         uint32_t R_cap,
                                         uint32_t D,
                                         std::span<const ExtField> eq_emb_c,
                                         std::span<const ExtField> eq_mm_c,
                                         std::span<ExtField> out_emb_rd,
                                         std::span<ExtField> out_mm_rd,
                                         GpuLinBarCache* retain_mm_cache_opt) {
    ARCHZKP_CHECK(w_fp.size() == static_cast<size_t>(R_cap) * D * D);
    ARCHZKP_CHECK(fold_w_dual(w_fp.data(), false, R_cap, D, eq_emb_c, eq_mm_c,
                              out_emb_rd, out_mm_rd, retain_mm_cache_opt));
}

void cuda_auth_fold_w_to_tree2(const Fp* d_st_w,
                              std::span<const uint8_t> w_packed,
                              std::span<const Fp> w_fp,
                              uint32_t D,
                              std::span<const ExtField> eq_emb_c,
                              std::span<const ExtField> eq_mm_c,
                              std::span<ExtField> out_emb,
                              std::span<ExtField> out_mm,
                              std::span<const uint32_t> first_op,
                              GpuLinBarCache& cache,
                              std::span<const uint32_t> nonzero_blocks) {
    ARCHZKP_CHECK(cuda_try_auth_fold_w_to_tree2(
        d_st_w, w_packed, w_fp, D, eq_emb_c, eq_mm_c, out_emb, out_mm, first_op, cache, nonzero_blocks));
}

bool cuda_try_auth_fold_w_to_tree2(const Fp* d_st_w,
                                  std::span<const uint8_t> w_packed,
                                  std::span<const Fp> w_fp,
                                  uint32_t D,
                                  std::span<const ExtField> eq_emb_c,
                                  std::span<const ExtField> eq_mm_c,
                                  std::span<ExtField> out_emb,
                                  std::span<ExtField> out_mm,
                                  std::span<const uint32_t> first_op,
                                  GpuLinBarCache& cache,
                                  std::span<const uint32_t> nonzero_blocks) {
    ARCHZKP_CHECK(!first_op.empty());
    const uint32_t R_cap = static_cast<uint32_t>(first_op.size());
    if (d_st_w != nullptr || w_packed.empty()) {
        ARCHZKP_CHECK(d_st_w != nullptr || w_fp.size() == static_cast<size_t>(R_cap) * D * D);
        const Fp* weights = d_st_w != nullptr ? d_st_w : w_fp.data();
        return fold_w_dual(weights, d_st_w != nullptr, R_cap, D, eq_emb_c, eq_mm_c,
                           out_emb, out_mm, &cache, first_op, nullptr, 0, nonzero_blocks);
    }
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * D * D * 3ULL);
    return fold_w_dual(w_packed.data(), false, R_cap, D, eq_emb_c, eq_mm_c,
                       out_emb, out_mm, &cache, first_op, nullptr, 0, nonzero_blocks);
}

bool cuda_auth_fold_w_to_tree2(const CompactFpRowSource& source,
                              size_t elem_offset,
                              uint32_t D,
                              std::span<const ExtField> eq_emb_c,
                              std::span<const ExtField> eq_mm_c,
                              std::span<ExtField> out_emb,
                              std::span<ExtField> out_mm,
                              std::span<const uint32_t> first_op,
                              GpuLinBarCache& cache,
                              std::span<const uint32_t> nonzero_blocks) {
    if (first_op.empty() || D == 0U) return false;
    const uint32_t R_cap = static_cast<uint32_t>(first_op.size());
    const size_t count = static_cast<size_t>(R_cap) * D * D;
    const size_t total = source.m_rows() * source.k_data();
    if (elem_offset > total || count > total - elem_offset) return false;
    using Codec = CompactFpRowSource::Codec;
    {
        auto read = source.lock_device_segments_in_range(elem_offset, count);
        const auto segments = read.segments();
        if (segments.size() == 1 && elem_offset >= segments.front().offset) {
            const auto& seg = segments.front();
            const size_t off = elem_offset - seg.offset;
            if (off <= seg.count && count <= seg.count - off &&
                (seg.codec == Codec::PACKED_INT20_SIGNED || seg.codec == Codec::FP64)) {
                const auto device_owner = seg.device_owner;
                const bool device = seg.device_bytes != nullptr;
                const auto* bytes = device ? static_cast<const uint8_t*>(seg.device_bytes) : seg.bytes.data();
                if (seg.codec == Codec::PACKED_INT20_SIGNED) {
                    if (device) read.mark_cuda_work();
                    return fold_w_dual(bytes + off * 3ULL, device, R_cap, D, eq_emb_c, eq_mm_c,
                                       out_emb, out_mm, &cache, first_op, nullptr, 0, nonzero_blocks);
                }
                if (reinterpret_cast<uintptr_t>(bytes) % alignof(Fp) == 0) {
                    if (device) read.mark_cuda_work();
                    return fold_w_dual(reinterpret_cast<const Fp*>(bytes) + off, device, R_cap, D, eq_emb_c, eq_mm_c,
                                       out_emb, out_mm, &cache, first_op, nullptr, 0, nonzero_blocks);
                }
            }
        }
    }
    return fold_w_dual<Fp>(nullptr, false, R_cap, D, eq_emb_c, eq_mm_c,
                           out_emb, out_mm, &cache, first_op, &source, elem_offset, nonzero_blocks);
}

bool cuda_scan_nonzero_w_blocks_dev(const uint8_t* d_w_packed,
                                    uint32_t R_cap,
                                    uint32_t D,
                                    std::vector<uint32_t>& nonzero_ids_out) {
    nonzero_ids_out.clear();
    if (R_cap == 0U || D == 0U) return true;
    if (d_w_packed == nullptr) return false;
    if (cuda_pools_free_vram_bytes() < static_cast<size_t>(R_cap) + (16ULL << 20)) return false;

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> d_flags;
    if (!try_cuda_alloc(&d_flags.ptr, static_cast<size_t>(R_cap), "scan_nz_w/flags")) return false;
    PoolsStreamSyncGuard guard{ctx};

    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    scan_nonzero_w_blocks_kernel<<<R_cap, 256U, 0, ctx.streams[0]>>>(
        d_w_packed, R_cap, block_bytes, d_flags.get());
    check_cuda(cudaGetLastError(), "scan_nz_w/launch");
    std::vector<uint8_t> h_flags(R_cap, 0U);
    check_cuda(cudaMemcpyAsync(h_flags.data(), d_flags.get(), R_cap,
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "scan_nz_w/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "scan_nz_w/sync");
    guard.active = false;

    nonzero_ids_out.reserve(R_cap);
    for (uint32_t r = 0U; r < R_cap; ++r) {
        if (h_flags[r] != 0U) nonzero_ids_out.push_back(r);
    }
    return true;
}

void cuda_auth_fold_w_packed_1axis_pair(std::span<const uint8_t> w_packed,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_c0,
                                        std::span<const ExtField> eq_c1,
                                        std::span<ExtField> out_rd0,
                                        std::span<ExtField> out_rd1) {
    cuda_auth_fold_w_packed_dual_1axis(w_packed, R_cap, D, eq_c0, eq_c1, out_rd0, out_rd1, nullptr);
}

void cuda_gather_and_dot_mm_bars(std::span<const ExtField> x_bar,
                                 std::span<const ExtField> w_bar,
                                 std::span<const uint32_t> src_x,
                                 std::span<const uint32_t> wid,
                                 uint32_t I_mm,
                                 uint32_t D,
                                 std::span<ExtField> out_p_mm) {
    if (I_mm == 0U || D == 0U) return;
    ARCHZKP_CHECK(src_x.size() == I_mm && wid.size() == I_mm && out_p_mm.size() == I_mm);
    ARCHZKP_CHECK((x_bar.size() % D) == 0ULL && (w_bar.size() % D) == 0ULL);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const size_t xb_bytes = x_bar.size() * sizeof(ExtField);
    const size_t wb_bytes = w_bar.size() * sizeof(ExtField);
    const size_t idx_bytes = static_cast<size_t>(I_mm) * sizeof(uint32_t);
    const size_t out_bytes = static_cast<size_t>(I_mm) * sizeof(ExtField);

    constexpr size_t kStageChunk = 16ULL * 1024ULL * 1024ULL;
    const size_t max_in_bytes = std::max<size_t>(std::max<size_t>(xb_bytes, wb_bytes), idx_bytes);
    const size_t pin_in_need = std::min<size_t>(max_in_bytes, kStageChunk);
    const bool use_pin_in = (pin_in_need > 0ULL && pin_in_need <= PoolsGpuContext::kMaxPinInBytes);
    const bool use_pin_out = (out_bytes <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pin_in) {
        ctx.ensure_pin_in(pin_in_need);
    }
    if (use_pin_out) {
        ctx.ensure_pin_out0(out_bytes);
    }

    const size_t need_dev = align256(xb_bytes) +
                            align256(wb_bytes) +
                            2ULL * align256(idx_bytes) +
                            align256(out_bytes);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_xb = ba.take<ExtField>(x_bar.size());
    ExtField* d_wb = ba.take<ExtField>(w_bar.size());
    uint32_t* d_sx = ba.take<uint32_t>(I_mm);
    uint32_t* d_wid = ba.take<uint32_t>(I_mm);
    ExtField* d_out = ba.take<ExtField>(I_mm);

    bool pending[2] = {false, false};
    int slot = 0;
    auto enqueue_h2d = [&](void* d_dst, const void* h_src, size_t nbytes, const char* tag) {
        if (nbytes == 0ULL) return;
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        if (!use_pin_in) {
            check_cuda(cudaMemcpyAsync(dst_b, src_b, nbytes, cudaMemcpyHostToDevice, ctx.streams[slot]), tag);
            check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), tag);
            pending[slot] = true;
            slot ^= 1;
            return;
        }
        for (size_t off = 0ULL; off < nbytes; off += kStageChunk) {
            if (pending[slot]) {
                check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), tag);
                pending[slot] = false;
            }
            const size_t cnt = std::min<size_t>(kStageChunk, nbytes - off);
            parallel_host_memcpy_omp(ctx.h_pin_in[slot], src_b + off, cnt);
            check_cuda(cudaMemcpyAsync(dst_b + off, ctx.h_pin_in[slot], cnt,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), tag);
            check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), tag);
            pending[slot] = true;
            slot ^= 1;
        }
    };

    enqueue_h2d(d_xb, x_bar.data(), xb_bytes, "mm_dot/H2D x_bar");
    enqueue_h2d(d_wb, w_bar.data(), wb_bytes, "mm_dot/H2D w_bar");
    enqueue_h2d(d_sx, src_x.data(), idx_bytes, "mm_dot/H2D src_x");
    enqueue_h2d(d_wid, wid.data(), idx_bytes, "mm_dot/H2D wid");

    if (pending[1]) {
        check_cuda(cudaStreamWaitEvent(ctx.streams[0], ctx.done_ev[1], 0), "mm_dot/wait1");
    }

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const unsigned grid = (I_mm + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    gather_and_dot_mm_bars_kernel<<<grid, kBlock, 0, ctx.streams[0]>>>(
        d_xb, d_wb, d_sx, d_wid, I_mm, D, d_out);
    check_cuda(cudaGetLastError(), "mm_dot/launch");
    if (use_pin_out) {
        check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[0], d_out, out_bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[0]), "mm_dot/D2H out");
        check_cuda(cudaStreamSynchronize(ctx.streams[0]), "mm_dot/sync");
        parallel_host_memcpy_omp(out_p_mm.data(), ctx.h_pin_out0[0], out_bytes);
    } else {
        check_cuda(cudaMemcpyAsync(out_p_mm.data(), d_out, out_bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[0]), "mm_dot/D2H out");
        check_cuda(cudaStreamSynchronize(ctx.streams[0]), "mm_dot/sync");
    }
    if (pending[1]) {
        check_cuda(cudaEventSynchronize(ctx.done_ev[1]), "mm_dot/sync1");
    }
    guard.active = false;
}

void cuda_auth_fold_w_packed_2axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_r) {
    if (R_cap == 0U || D == 0U) return;
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * block_bytes);
    ARCHZKP_CHECK(eq_k.size() == D && eq_c.size() == D && out_r.size() == R_cap);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const uint32_t r_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / block_bytes));
    const uint32_t r_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / sizeof(ExtField)));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, std::min<uint32_t>(r_lim_in, r_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(r_alloc) * block_bytes;
    const size_t chunk_out_b = static_cast<size_t>(r_alloc) * sizeof(ExtField);
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = 2ULL * align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_eqc = ba.take<ExtField>(D);
    uint8_t* d_w[2] = {ba.take<uint8_t>(chunk_in_b), ba.take<uint8_t>(chunk_in_b)};
    ExtField* d_out[2] = {ba.take<ExtField>(r_alloc), ba.take<ExtField>(r_alloc)};

    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_fold2/H2D eq_k");
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_fold2/H2D eq_c");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "w_fold2/sync eq");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_r0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "w_fold2/evSync");
        if (use_pinned) {
            std::memcpy(out_r.data() + pend_r0[slot], ctx.h_pin_out0[slot],
                        static_cast<size_t>(pend_cnt[slot]) * sizeof(ExtField));
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        flush_slot(slot);
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        const size_t w_bytes = static_cast<size_t>(r_cnt) * block_bytes;
        const size_t o_bytes = static_cast<size_t>(r_cnt) * sizeof(ExtField);
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     w_packed.data() + static_cast<size_t>(r0) * block_bytes, w_bytes);
            check_cuda(cudaMemcpyAsync(d_w[slot], ctx.h_pin_in[slot], w_bytes,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "w_fold2/H2D w");
        } else {
            check_cuda(cudaMemcpyAsync(d_w[slot], w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                                       w_bytes, cudaMemcpyHostToDevice, ctx.streams[slot]), "w_fold2/H2D w");
        }
        auth_fold_w_packed_2axis_kernel<<<r_cnt, kBlock, 0, ctx.streams[slot]>>>(
            d_w[slot], r_cnt, D, d_eqk, d_eqc, d_out[slot]);
        check_cuda(cudaGetLastError(), "w_fold2/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_out[slot], o_bytes,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "w_fold2/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_r.data() + r0, d_out[slot], o_bytes,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "w_fold2/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "w_fold2/evRec");
        pending[slot] = true;
        pend_r0[slot] = r0;
        pend_cnt[slot] = r_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

template <typename IntT>
static void run_auth_fold_int_bc(std::span<const IntT> src_abc,
                                 uint32_t A,
                                 uint32_t B,
                                 uint32_t C,
                                 std::span<const ExtField> eq_b,
                                 std::span<const ExtField> eq_c,
                                 std::span<ExtField> out_a,
                                 std::span<const uint32_t> active_ids = {}) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
    ARCHZKP_CHECK(src_abc.size() == static_cast<size_t>(A) * bc);
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C && out_a.size() == A);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const size_t slice_bytes = bc * sizeof(IntT);
    const uint32_t a_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / slice_bytes));
    const uint32_t a_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / sizeof(ExtField)));
    const uint32_t a_alloc = std::min<uint32_t>(A, std::min<uint32_t>(a_lim_in, a_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(a_alloc) * slice_bytes;
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * sizeof(ExtField);
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    const bool use_active = !active_ids.empty() && active_ids.size() < A && use_pinned;
    if (use_active) {
        std::memset(static_cast<void*>(out_a.data()), 0, out_a.size_bytes());
    }
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(B);
    ExtField* d_eqc = ba.take<ExtField>(C);
    IntT* d_src[2] = {ba.take<IntT>(static_cast<size_t>(a_alloc) * bc),
                      ba.take<IntT>(static_cast<size_t>(a_alloc) * bc)};
    ExtField* d_out[2] = {ba.take<ExtField>(a_alloc), ba.take<ExtField>(a_alloc)};

    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_bc/H2D eq_b");
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_bc/H2D eq_c");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_bc/sync eq");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_bc/evSync");
        if (use_active) {
            const auto* src_ext = reinterpret_cast<const ExtField*>(ctx.h_pin_out0[slot]);
            for (uint32_t i = 0U; i < pend_cnt[slot]; ++i) {
                out_a[active_ids[pend_a0[slot] + i]] = src_ext[i];
            }
        } else if (use_pinned) {
            std::memcpy(out_a.data() + pend_a0[slot], ctx.h_pin_out0[slot],
                        static_cast<size_t>(pend_cnt[slot]) * sizeof(ExtField));
        }
        pending[slot] = false;
    };

    int slot = 0;
    const uint32_t total_a = use_active ? static_cast<uint32_t>(active_ids.size()) : A;
    for (uint32_t a0 = 0U; a0 < total_a; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, total_a - a0);
        const size_t in_b = static_cast<size_t>(a_cnt) * slice_bytes;
        const size_t out_b = static_cast<size_t>(a_cnt) * sizeof(ExtField);
        if (use_active) {
            auto* h_dst = reinterpret_cast<IntT*>(ctx.h_pin_in[slot]);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (a_cnt >= 64U)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(a_cnt); ++i) {
                const uint32_t a = active_ids[a0 + static_cast<uint32_t>(i)];
                std::memcpy(h_dst + static_cast<size_t>(i) * bc,
                            src_abc.data() + static_cast<size_t>(a) * bc, slice_bytes);
            }
            check_cuda(cudaMemcpyAsync(d_src[slot], h_dst, in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_bc/H2D act src");
        } else if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     src_abc.data() + static_cast<size_t>(a0) * bc, in_b);
            check_cuda(cudaMemcpyAsync(d_src[slot], ctx.h_pin_in[slot], in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_bc/H2D src");
        } else {
            check_cuda(cudaMemcpyAsync(d_src[slot], src_abc.data() + static_cast<size_t>(a0) * bc,
                                       in_b, cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_bc/H2D src");
        }
        auth_fold_int_bc_kernel<IntT><<<a_cnt, kBlock, 0, ctx.streams[slot]>>>(
            d_src[slot], a_cnt, B, C, d_eqb, d_eqc, d_out[slot]);
        check_cuda(cudaGetLastError(), "fold_bc/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_bc/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_a.data() + a0, d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_bc/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "fold_bc/evRec");
        pending[slot] = true;
        pend_a0[slot] = a0;
        pend_cnt[slot] = a_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

void cuda_auth_fold_i32_bc(std::span<const int32_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a,
                           std::span<const uint32_t> active_ids) {
    run_auth_fold_int_bc<int32_t>(src_abc, A, B, C, eq_b, eq_c, out_a, active_ids);
}

void cuda_auth_fold_i64_bc(std::span<const int64_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a) {
    run_auth_fold_int_bc<int64_t>(src_abc, A, B, C, eq_b, eq_c, out_a);
}

template <typename T>
static void auth_fold_device_bc(const T* d_src_abc,
                              uint32_t A,
                              uint32_t B,
                              uint32_t C,
                              std::span<const ExtField> eq_b,
                              std::span<const ExtField> eq_c,
                              std::span<ExtField> out_a,
                              std::span<const uint32_t> active_ids = {}) {
    if (A == 0U || B == 0U || C == 0U) return;
    ARCHZKP_CHECK(d_src_abc != nullptr);
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C && out_a.size() == A);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_act = !active_ids.empty() && active_ids.size() < A;
    const size_t out_b = static_cast<size_t>(A) * sizeof(ExtField);
    const size_t act_b = use_act ? align256(active_ids.size_bytes()) : 0ULL;
    const size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            align256(out_b) + act_b;
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(B);
    ExtField* d_eqc = ba.take<ExtField>(C);
    ExtField* d_out = ba.take<ExtField>(A);
    uint32_t* d_act = use_act ? ba.take<uint32_t>(active_ids.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "fold_dev_bc/H2D eq_b");
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "fold_dev_bc/H2D eq_c");
    if (use_act) {
        const uint32_t n_act = static_cast<uint32_t>(active_ids.size());
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "fold_dev_bc/zero");
        check_cuda(cudaMemcpyAsync(d_act, active_ids.data(), active_ids.size_bytes(),
                                   cudaMemcpyHostToDevice, st), "fold_dev_bc/H2D act");
        if constexpr (std::is_same_v<T, Fp>) {
            auth_fold_fp_bc_active_kernel<<<n_act, 256U, 0, st>>>(
                d_src_abc, d_act, n_act, B, C, d_eqb, d_eqc, d_out);
        } else {
            auth_fold_int_bc_active_kernel<T><<<n_act, 256U, 0, st>>>(
                d_src_abc, d_act, n_act, B, C, d_eqb, d_eqc, d_out);
        }
    } else {
        if constexpr (std::is_same_v<T, Fp>) {
            auth_fold_fp_bc_kernel<<<A, 256U, 0, st>>>(
                d_src_abc, A, B, C, d_eqb, d_eqc, d_out);
        } else {
            auth_fold_int_bc_kernel<T><<<A, 256U, 0, st>>>(
                d_src_abc, A, B, C, d_eqb, d_eqc, d_out);
        }
    }
    check_cuda(cudaGetLastError(), "fold_dev_bc/launch");
    check_cuda(cudaMemcpyAsync(out_a.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, st), "fold_dev_bc/D2H out");
    check_cuda(cudaStreamSynchronize(st), "fold_dev_bc/sync");
    guard.active = false;
}

void cuda_auth_fold_dev_fp_bc(const Fp* src, uint32_t A, uint32_t B, uint32_t C,
                              std::span<const ExtField> eq_b, std::span<const ExtField> eq_c,
                              std::span<ExtField> out, std::span<const uint32_t> active_ids) {
    auth_fold_device_bc(src, A, B, C, eq_b, eq_c, out, active_ids);
}

void cuda_auth_fold_dev_i32_bc(const int32_t* src, uint32_t A, uint32_t B, uint32_t C,
                               std::span<const ExtField> eq_b, std::span<const ExtField> eq_c,
                               std::span<ExtField> out, std::span<const uint32_t> active_ids) {
    auth_fold_device_bc(src, A, B, C, eq_b, eq_c, out, active_ids);
}

template <typename T>
static void auth_fold_device_c(const T* d_src_abc,
                               uint32_t A,
                               uint32_t B,
                               uint32_t C,
                               std::span<const ExtField> eq_c,
                               std::span<ExtField> out_ab,
                               std::span<const uint32_t> active_ids) {
    if (A == 0U || B == 0U || C == 0U) return;
    ARCHZKP_CHECK(d_src_abc != nullptr);
    const size_t ab_tot = static_cast<size_t>(A) * static_cast<size_t>(B);
    ARCHZKP_CHECK(eq_c.size() == C && out_ab.size() == ab_tot);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_act = !active_ids.empty() && active_ids.size() < A;
    const uint32_t a_eff = use_act ? static_cast<uint32_t>(active_ids.size()) : A;
    const size_t out_b = ab_tot * sizeof(ExtField);
    const size_t act_b = use_act ? align256(active_ids.size_bytes()) : 0ULL;
    const size_t need_dev = align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            align256(out_b) + act_b;
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqc = ba.take<ExtField>(C);
    ExtField* d_out = ba.take<ExtField>(ab_tot);
    uint32_t* d_act = use_act ? ba.take<uint32_t>(active_ids.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "fold_dev_c/H2D eq_c");
    if (use_act) {
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "fold_dev_c/zero");
        check_cuda(cudaMemcpyAsync(d_act, active_ids.data(), active_ids.size_bytes(),
                                   cudaMemcpyHostToDevice, st), "fold_dev_c/H2D act");
    }
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const size_t work_ab = static_cast<size_t>(a_eff) * B;
    const unsigned grid = static_cast<unsigned>((work_ab + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
    auth_fold_dev_c_active_kernel<T><<<grid, kBlock, 0, st>>>(
        d_src_abc, d_act, a_eff, B, C, d_eqc, d_out);
    check_cuda(cudaGetLastError(), "fold_dev_c/launch");
    check_cuda(cudaMemcpyAsync(out_ab.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, st), "fold_dev_c/D2H out");
    check_cuda(cudaStreamSynchronize(st), "fold_dev_c/sync");
    guard.active = false;
}

void cuda_auth_fold_dev_fp_c(const Fp* d_src_abc,
                             uint32_t A,
                             uint32_t B,
                             uint32_t C,
                             std::span<const ExtField> eq_c,
                             std::span<ExtField> out_ab,
                             std::span<const uint32_t> active_ids) {
    auth_fold_device_c<Fp>(d_src_abc, A, B, C, eq_c, out_ab, active_ids);
}

void cuda_auth_fold_dev_i32_c(const int32_t* d_src_abc,
                              uint32_t A,
                              uint32_t B,
                              uint32_t C,
                              std::span<const ExtField> eq_c,
                              std::span<ExtField> out_ab,
                              std::span<const uint32_t> active_ids) {
    auth_fold_device_c<int32_t>(d_src_abc, A, B, C, eq_c, out_ab, active_ids);
}

void cuda_auth_fold_bus_wiring_dev_batch(std::span<const BusWiringDevFoldTask> tasks,
                                         uint32_t B,
                                         uint32_t C,
                                         std::span<const ExtField> eq_b,
                                         std::span<const ExtField> eq_c) {
    if (tasks.empty() || B == 0U || C == 0U) return;
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C);

    size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                      align256(static_cast<size_t>(C) * sizeof(ExtField));
    for (const auto& t : tasks) {
        if (t.A == 0U) continue;
        ARCHZKP_CHECK(t.d_src != nullptr && t.out_a.size() == t.A);
        need_dev += align256(static_cast<size_t>(t.A) * sizeof(ExtField));
        if (!t.active_ids.empty() && t.active_ids.size() < t.A) {
            need_dev += align256(t.active_ids.size_bytes());
        }
    }

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(B);
    ExtField* d_eqc = ba.take<ExtField>(C);

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "bw_batch/H2D eq_b");
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "bw_batch/H2D eq_c");

    for (const auto& t : tasks) {
        if (t.A == 0U) continue;
        const size_t out_b = static_cast<size_t>(t.A) * sizeof(ExtField);
        ExtField* d_out = ba.take<ExtField>(t.A);
        const bool use_act = !t.active_ids.empty() && t.active_ids.size() < t.A;
        if (use_act) {
            const uint32_t n_act = static_cast<uint32_t>(t.active_ids.size());
            uint32_t* d_act = ba.take<uint32_t>(n_act);
            check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "bw_batch/zero");
            check_cuda(cudaMemcpyAsync(d_act, t.active_ids.data(), t.active_ids.size_bytes(),
                                       cudaMemcpyHostToDevice, st), "bw_batch/H2D act");
            if (t.is_fp) {
                auth_fold_fp_bc_active_kernel<<<n_act, 256U, 0, st>>>(
                    static_cast<const Fp*>(t.d_src), d_act, n_act, B, C, d_eqb, d_eqc, d_out);
            } else {
                auth_fold_int_bc_active_kernel<int32_t><<<n_act, 256U, 0, st>>>(
                    static_cast<const int32_t*>(t.d_src), d_act, n_act, B, C, d_eqb, d_eqc, d_out);
            }
        } else {
            if (t.is_fp) {
                auth_fold_fp_bc_kernel<<<t.A, 256U, 0, st>>>(
                    static_cast<const Fp*>(t.d_src), t.A, B, C, d_eqb, d_eqc, d_out);
            } else {
                auth_fold_int_bc_kernel<int32_t><<<t.A, 256U, 0, st>>>(
                    static_cast<const int32_t*>(t.d_src), t.A, B, C, d_eqb, d_eqc, d_out);
            }
        }
        check_cuda(cudaGetLastError(), "bw_batch/launch");
        check_cuda(cudaMemcpyAsync(t.out_a.data(), d_out, out_b,
                                   cudaMemcpyDeviceToHost, st), "bw_batch/D2H");
    }
    check_cuda(cudaStreamSynchronize(st), "bw_batch/sync");
    guard.active = false;
}

template <typename X>
static void auth_fold_x_bar_device_b(const X* d_x,
                                   uint32_t S_cap,
                                   uint32_t T,
                                   uint32_t D,
                                   std::span<const ExtField> eq_t,
                                   std::span<ExtField> out_sd,
                                   GpuLinBarCache* retain_x_cache_opt,
                                   std::span<const uint32_t> active_ids = {}) {
    if (S_cap == 0U || T == 0U || D == 0U) return;
    ARCHZKP_CHECK(d_x != nullptr);
    const size_t bc = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t total_out_elems = static_cast<size_t>(S_cap) * D;
    ARCHZKP_CHECK(eq_t.size() == T && out_sd.size() == total_out_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    ExtField* d_x_bar_retained = nullptr;
    const size_t xbar_bytes = total_out_elems * sizeof(ExtField);
    if (retain_x_cache_opt != nullptr) {
        if (cuda_pools_free_vram_bytes() >= xbar_bytes + (512ULL << 20)) {
            if (retain_x_cache_opt->impl == nullptr) {
                retain_x_cache_opt->impl = new GpuLinBarCacheImpl();
            }
            auto* ci = static_cast<GpuLinBarCacheImpl*>(retain_x_cache_opt->impl);
            if (ci->d_x_bar != nullptr) {
                (void)cudaFree(ci->d_x_bar);
                ci->d_x_bar = nullptr;
            }
            if (cudaMalloc(&ci->d_x_bar, xbar_bytes) == cudaSuccess) {
                ci->x_S = S_cap;
                ci->x_D = D;
                d_x_bar_retained = ci->d_x_bar;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    const size_t out_per_a = static_cast<size_t>(D) * sizeof(ExtField);
    const uint32_t a_lim_out =
        static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_a));
    const uint32_t a_alloc = std::min<uint32_t>(S_cap, a_lim_out);
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * out_per_a;
    const bool use_pinned = (chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    const bool use_act = !active_ids.empty() && active_ids.size() < S_cap && use_pinned;
    const bool use_imma = std::is_same_v<X, int32_t> && T >= 32U && (T & 31U) == 0U &&
                          T <= 4096U && (D & 15U) == 0U;
    if (use_pinned) {
        ctx.ensure_pin_out0(chunk_out_b);
    }

    std::vector<uint32_t> h_eq_imma;
    ExtField bias_t = ExtField::zero();
    if (use_imma) {
        ExtField sum_t = ExtField::zero();
        ExtField sum_unused = ExtField::zero();
        pack_ext_eq_s8_for_imma(eq_t, {}, h_eq_imma, sum_t, sum_unused);
        bias_t = sum_t * Fp(1ULL << 31U);
    }

    const bool need_d_out = (d_x_bar_retained == nullptr) || use_act;
    const size_t imma_eq_b = use_imma ? align256(h_eq_imma.size() * sizeof(uint32_t)) : 0ULL;
    const size_t act_b = use_act ? 2ULL * align256(static_cast<size_t>(a_alloc) * sizeof(uint32_t)) : 0ULL;
    const size_t need_dev = align256(static_cast<size_t>(T) * sizeof(ExtField)) + imma_eq_b + act_b +
                            2ULL * (need_d_out ? align256(chunk_out_b) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(T);
    uint32_t* d_eq_imma = use_imma ? ba.take<uint32_t>(h_eq_imma.size()) : nullptr;
    uint32_t* d_act[2] = {
        use_act ? ba.take<uint32_t>(a_alloc) : nullptr,
        use_act ? ba.take<uint32_t>(a_alloc) : nullptr,
    };
    ExtField* d_out[2] = {
        need_d_out ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
        need_d_out ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
    };

    check_cuda(cudaMemcpyAsync(d_eqb, eq_t.data(), static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_dev_b/H2D eq_b");
    if (use_imma) {
        check_cuda(cudaMemcpyAsync(d_eq_imma, h_eq_imma.data(), h_eq_imma.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx.streams[0]), "fold_dev_b/H2D eq_imma");
    }
    if (use_act && d_x_bar_retained != nullptr) {
        check_cuda(cudaMemsetAsync(d_x_bar_retained, 0, xbar_bytes, ctx.streams[0]), "fold_dev_b/zero retained");
    }
    if (use_act) {
        std::vector<uint8_t> act_mask(S_cap, 0U);
        for (uint32_t s : active_ids) {
            ARCHZKP_CHECK(s < S_cap);
            act_mask[s] = 1U;
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (S_cap >= 512U)
#endif
        for (int64_t s = 0; s < static_cast<int64_t>(S_cap); ++s) {
            if (act_mask[static_cast<size_t>(s)] == 0U) {
                std::memset(static_cast<void*>(out_sd.data() + static_cast<size_t>(s) * D), 0, out_per_a);
            }
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_dev_b/sync eq_b");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_dev_b/evSync");
        if (use_act) {
            const uint32_t base_i = pend_a0[slot];
            const uint32_t cnt = pend_cnt[slot];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 128U)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                const uint32_t s = active_ids[base_i + static_cast<uint32_t>(i)];
                std::memcpy(out_sd.data() + static_cast<size_t>(s) * D,
                            ctx.h_pin_out0[slot] + static_cast<size_t>(i) * out_per_a, out_per_a);
            }
        } else if (use_pinned) {
            parallel_host_memcpy_omp(out_sd.data() + static_cast<size_t>(pend_a0[slot]) * D,
                                     ctx.h_pin_out0[slot],
                                     static_cast<size_t>(pend_cnt[slot]) * out_per_a);
        }
        pending[slot] = false;
    };

    int slot = 0;
    const uint32_t total_a = use_act ? static_cast<uint32_t>(active_ids.size()) : S_cap;
    for (uint32_t a0 = 0U; a0 < total_a; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, total_a - a0);
        const size_t total = static_cast<size_t>(a_cnt) * D;
        const size_t out_b = total * sizeof(ExtField);
        const auto st = ctx.streams[slot];
        if (use_act) {
            check_cuda(cudaMemcpyAsync(d_act[slot], active_ids.data() + a0,
                                       static_cast<size_t>(a_cnt) * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, st), "fold_dev_b/H2D act");
        }
        ExtField* d_dst = use_act ? d_out[slot]
                                  : ((d_x_bar_retained != nullptr)
                                         ? (d_x_bar_retained + static_cast<size_t>(a0) * D)
                                         : d_out[slot]);
        ExtField* d_ret = use_act ? d_x_bar_retained : nullptr;
        const X* x_ptr = use_act ? d_x : (d_x + static_cast<size_t>(a0) * bc);
        const uint32_t* act_ptr = use_act ? d_act[slot] : nullptr;

        if constexpr (std::is_same_v<X, int32_t>) {
            if (use_imma) {
                static std::atomic<bool> smem_set_xb_dev{false};
                set_max_smem_carveout_once(
                    reinterpret_cast<const void*>(auth_fold_i32_b_imma_kernel), smem_set_xb_dev);
                const size_t total_warps = static_cast<size_t>(a_cnt) * (D >> 4U);
                const unsigned grid = static_cast<unsigned>((total_warps + 3ULL) / 4ULL);
                auth_fold_i32_b_imma_kernel<<<grid, 128U, 0, st>>>(
                    x_ptr, act_ptr, act_ptr, a_cnt, T, D, d_eq_imma, d_eqb, bias_t, d_dst, d_ret);
            } else if (use_act) {
                const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
                auth_fold_i32_b_active_kernel<<<grid, kBlock, 0, st>>>(
                    x_ptr, act_ptr, act_ptr, a_cnt, T, D, d_eqb, d_dst, d_ret);
            } else {
                const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
                auth_fold_i32_b_kernel<<<grid, kBlock, 0, st>>>(x_ptr, a_cnt, T, D, d_eqb, d_dst);
            }
        } else {
            const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
            if (use_act) {
                auth_fold_fp_b_active_kernel<<<grid, kBlock, 0, st>>>(
                    x_ptr, act_ptr, act_ptr, a_cnt, T, D, d_eqb, d_dst, d_ret);
            } else {
                auth_fold_fp_b_kernel<<<grid, kBlock, 0, st>>>(x_ptr, a_cnt, T, D, d_eqb, d_dst);
            }
        }
        check_cuda(cudaGetLastError(), "fold_dev_b/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_dst, out_b,
                                       cudaMemcpyDeviceToHost, st), "fold_dev_b/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_sd.data() + static_cast<size_t>(a0) * D, d_dst,
                                       out_b, cudaMemcpyDeviceToHost, st), "fold_dev_b/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], st), "fold_dev_b/evRec");
        pending[slot] = true;
        pend_a0[slot] = a0;
        pend_cnt[slot] = a_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}


void cuda_auth_fold_x_bar_dev_fp_b(const Fp* x, uint32_t S_cap, uint32_t T, uint32_t D,
                                  std::span<const ExtField> eq_t, std::span<ExtField> out,
                                  GpuLinBarCache* cache, std::span<const uint32_t> active_ids) {
    auth_fold_x_bar_device_b(x, S_cap, T, D, eq_t, out, cache, active_ids);
}

void cuda_auth_fold_x_bar_dev_i32_b(const int32_t* x, uint32_t S_cap, uint32_t T, uint32_t D,
                                   std::span<const ExtField> eq_t, std::span<ExtField> out,
                                   GpuLinBarCache* cache, std::span<const uint32_t> active_ids) {
    auth_fold_x_bar_device_b(x, S_cap, T, D, eq_t, out, cache, active_ids);
}

void cuda_auth_fold_x_bar_b(std::span<const int32_t> x_src,
                            uint32_t S_cap,
                            uint32_t T,
                            uint32_t D,
                            std::span<const ExtField> eq_t,
                            std::span<ExtField> out_sd,
                            GpuLinBarCache* retain_x_cache_opt,
                            std::span<const uint32_t> active_ids) {
    if (S_cap == 0U || T == 0U || D == 0U) return;
    const size_t bc = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t total_out_elems = static_cast<size_t>(S_cap) * D;
    ARCHZKP_CHECK(x_src.size() == static_cast<size_t>(S_cap) * bc);
    ARCHZKP_CHECK(eq_t.size() == T && out_sd.size() == total_out_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    ExtField* d_x_bar_retained = nullptr;
    const size_t xbar_bytes = total_out_elems * sizeof(ExtField);
    if (retain_x_cache_opt != nullptr) {
        if (cuda_pools_free_vram_bytes() >= xbar_bytes + (512ULL << 20)) {
            if (retain_x_cache_opt->impl == nullptr) {
                retain_x_cache_opt->impl = new GpuLinBarCacheImpl();
            }
            auto* ci = static_cast<GpuLinBarCacheImpl*>(retain_x_cache_opt->impl);
            if (ci->d_x_bar != nullptr) {
                (void)cudaFree(ci->d_x_bar);
                ci->d_x_bar = nullptr;
            }
            if (cudaMalloc(&ci->d_x_bar, xbar_bytes) == cudaSuccess) {
                ci->x_S = S_cap;
                ci->x_D = D;
                d_x_bar_retained = ci->d_x_bar;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    const size_t slice_bytes = bc * sizeof(int32_t);
    const size_t out_per_a = static_cast<size_t>(D) * sizeof(ExtField);
    const uint32_t a_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / slice_bytes));
    const uint32_t a_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_a));
    const uint32_t a_alloc = std::min<uint32_t>(S_cap, std::min<uint32_t>(a_lim_in, a_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(a_alloc) * slice_bytes;
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * out_per_a;
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    const bool use_act = !active_ids.empty() && active_ids.size() < S_cap && use_pinned;
    const bool use_imma = T >= 32U && (T & 31U) == 0U && T <= 4096U && (D & 15U) == 0U;
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    std::vector<uint32_t> h_eq_imma;
    ExtField bias_t = ExtField::zero();
    if (use_imma) {
        ExtField sum_t = ExtField::zero();
        ExtField sum_unused = ExtField::zero();
        pack_ext_eq_s8_for_imma(eq_t, {}, h_eq_imma, sum_t, sum_unused);
        bias_t = sum_t * Fp(1ULL << 31U);
    }

    const bool need_d_out = (d_x_bar_retained == nullptr) || use_act;
    const bool need_d_act = use_act && (d_x_bar_retained != nullptr);
    const size_t imma_eq_b = use_imma ? align256(h_eq_imma.size() * sizeof(uint32_t)) : 0ULL;
    const size_t act_b = need_d_act ? 2ULL * align256(static_cast<size_t>(a_alloc) * sizeof(uint32_t)) : 0ULL;
    const size_t need_dev = align256(static_cast<size_t>(T) * sizeof(ExtField)) + imma_eq_b + act_b +
                            2ULL * (align256(chunk_in_b) + (need_d_out ? align256(chunk_out_b) : 0ULL));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(T);
    uint32_t* d_eq_imma = use_imma ? ba.take<uint32_t>(h_eq_imma.size()) : nullptr;
    uint32_t* d_act[2] = {
        need_d_act ? ba.take<uint32_t>(a_alloc) : nullptr,
        need_d_act ? ba.take<uint32_t>(a_alloc) : nullptr,
    };
    int32_t* d_src[2] = {ba.take<int32_t>(static_cast<size_t>(a_alloc) * bc),
                         ba.take<int32_t>(static_cast<size_t>(a_alloc) * bc)};
    ExtField* d_out[2] = {
        need_d_out ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
        need_d_out ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
    };

    check_cuda(cudaMemcpyAsync(d_eqb, eq_t.data(), static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_b/H2D eq_b");
    if (use_imma) {
        check_cuda(cudaMemcpyAsync(d_eq_imma, h_eq_imma.data(), h_eq_imma.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx.streams[0]), "fold_b/H2D eq_imma");
    }
    if (use_act && d_x_bar_retained != nullptr) {
        check_cuda(cudaMemsetAsync(d_x_bar_retained, 0, xbar_bytes, ctx.streams[0]), "fold_b/zero retained");
    }
    if (use_act) {
        std::vector<uint8_t> act_mask(S_cap, 0U);
        for (uint32_t s : active_ids) {
            ARCHZKP_CHECK(s < S_cap);
            act_mask[s] = 1U;
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (S_cap >= 512U)
#endif
        for (int64_t s = 0; s < static_cast<int64_t>(S_cap); ++s) {
            if (act_mask[static_cast<size_t>(s)] == 0U) {
                std::memset(static_cast<void*>(out_sd.data() + static_cast<size_t>(s) * D), 0, out_per_a);
            }
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_b/sync eq_b");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_b/evSync");
        if (use_act) {
            const uint32_t base_i = pend_a0[slot];
            const uint32_t cnt = pend_cnt[slot];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 128U)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                const uint32_t s = active_ids[base_i + static_cast<uint32_t>(i)];
                std::memcpy(out_sd.data() + static_cast<size_t>(s) * D,
                            ctx.h_pin_out0[slot] + static_cast<size_t>(i) * out_per_a, out_per_a);
            }
        } else if (use_pinned) {
            parallel_host_memcpy_omp(out_sd.data() + static_cast<size_t>(pend_a0[slot]) * D,
                                     ctx.h_pin_out0[slot],
                                     static_cast<size_t>(pend_cnt[slot]) * out_per_a);
        }
        pending[slot] = false;
    };

    int slot = 0;
    const uint32_t total_a = use_act ? static_cast<uint32_t>(active_ids.size()) : S_cap;
    for (uint32_t a0 = 0U; a0 < total_a; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, total_a - a0);
        const size_t in_b = static_cast<size_t>(a_cnt) * slice_bytes;
        const size_t total = static_cast<size_t>(a_cnt) * D;
        const size_t out_b = total * sizeof(ExtField);
        const auto st = ctx.streams[slot];
        if (use_act) {
            auto* h_dst = reinterpret_cast<int32_t*>(ctx.h_pin_in[slot]);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (a_cnt >= 64U)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(a_cnt); ++i) {
                const uint32_t s = active_ids[a0 + static_cast<uint32_t>(i)];
                std::memcpy(h_dst + static_cast<size_t>(i) * bc,
                            x_src.data() + static_cast<size_t>(s) * bc, slice_bytes);
            }
            check_cuda(cudaMemcpyAsync(d_src[slot], h_dst, in_b,
                                       cudaMemcpyHostToDevice, st), "fold_b/H2D act src");
            if (need_d_act) {
                check_cuda(cudaMemcpyAsync(d_act[slot], active_ids.data() + a0,
                                           static_cast<size_t>(a_cnt) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, st), "fold_b/H2D act");
            }
        } else if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     x_src.data() + static_cast<size_t>(a0) * bc, in_b);
            check_cuda(cudaMemcpyAsync(d_src[slot], ctx.h_pin_in[slot], in_b,
                                       cudaMemcpyHostToDevice, st), "fold_b/H2D src");
        } else {
            check_cuda(cudaMemcpyAsync(d_src[slot], x_src.data() + static_cast<size_t>(a0) * bc,
                                       in_b, cudaMemcpyHostToDevice, st), "fold_b/H2D src");
        }
        ExtField* d_dst = use_act ? d_out[slot]
                                  : ((d_x_bar_retained != nullptr)
                                         ? (d_x_bar_retained + static_cast<size_t>(a0) * D)
                                         : d_out[slot]);
        ExtField* d_ret = use_act ? d_x_bar_retained : nullptr;
        const uint32_t* act_ret = need_d_act ? d_act[slot] : nullptr;

        if (use_imma) {
            static std::atomic<bool> smem_set_xb_host{false};
            set_max_smem_carveout_once(
                reinterpret_cast<const void*>(auth_fold_i32_b_imma_kernel), smem_set_xb_host);
            const size_t total_warps = static_cast<size_t>(a_cnt) * (D >> 4U);
            const unsigned grid = static_cast<unsigned>((total_warps + 3ULL) / 4ULL);
            auth_fold_i32_b_imma_kernel<<<grid, 128U, 0, st>>>(
                d_src[slot], nullptr, act_ret, a_cnt, T, D, d_eq_imma, d_eqb, bias_t, d_dst, d_ret);
        } else if (use_act) {
            const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
            auth_fold_i32_b_active_kernel<<<grid, kBlock, 0, st>>>(
                d_src[slot], nullptr, act_ret, a_cnt, T, D, d_eqb, d_dst, d_ret);
        } else {
            const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
            auth_fold_i32_b_kernel<<<grid, kBlock, 0, st>>>(
                d_src[slot], a_cnt, T, D, d_eqb, d_dst);
        }
        check_cuda(cudaGetLastError(), "fold_b/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_dst, out_b,
                                       cudaMemcpyDeviceToHost, st), "fold_b/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_sd.data() + static_cast<size_t>(a0) * D, d_dst,
                                       out_b, cudaMemcpyDeviceToHost, st), "fold_b/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], st), "fold_b/evRec");
        pending[slot] = true;
        pend_a0[slot] = a0;
        pend_cnt[slot] = a_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

void cuda_auth_fold_i32_b(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_ac) {
    cuda_auth_fold_x_bar_b(src_abc, A, B, C, eq_b, out_ac, nullptr);
}

template <typename IntT>
static void run_auth_fold_int_c(std::span<const IntT> src_abc,
                                uint32_t A,
                                uint32_t B,
                                uint32_t C,
                                std::span<const ExtField> eq_c,
                                std::span<ExtField> out_ab) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t ab_tot = static_cast<size_t>(A) * static_cast<size_t>(B);
    ARCHZKP_CHECK(src_abc.size() == ab_tot * C);
    ARCHZKP_CHECK(eq_c.size() == C && out_ab.size() == ab_tot);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const size_t row_bytes = static_cast<size_t>(C) * sizeof(IntT);
    const size_t ab_lim_in = std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / row_bytes);
    const size_t ab_lim_out = std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / sizeof(ExtField));
    const size_t ab_alloc = std::min<size_t>(ab_tot, std::min<size_t>(ab_lim_in, ab_lim_out));
    const size_t chunk_in_b = ab_alloc * row_bytes;
    const size_t chunk_out_b = ab_alloc * sizeof(ExtField);
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqc = ba.take<ExtField>(C);
    IntT* d_src[2] = {ba.take<IntT>(ab_alloc * C), ba.take<IntT>(ab_alloc * C)};
    ExtField* d_out[2] = {ba.take<ExtField>(ab_alloc), ba.take<ExtField>(ab_alloc)};

    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_c/H2D eq_c");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_c/sync eq_c");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    bool pending[2] = {false, false};
    size_t pend_off[2] = {0ULL, 0ULL};
    size_t pend_cnt[2] = {0ULL, 0ULL};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_c/evSync");
        if (use_pinned) {
            std::memcpy(out_ab.data() + pend_off[slot], ctx.h_pin_out0[slot],
                        pend_cnt[slot] * sizeof(ExtField));
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (size_t ab0 = 0ULL; ab0 < ab_tot; ab0 += ab_alloc) {
        flush_slot(slot);
        const size_t cnt = std::min<size_t>(ab_alloc, ab_tot - ab0);
        const size_t in_b = cnt * row_bytes;
        const size_t out_b = cnt * sizeof(ExtField);
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot], src_abc.data() + ab0 * C, in_b);
            check_cuda(cudaMemcpyAsync(d_src[slot], ctx.h_pin_in[slot], in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_c/H2D src");
        } else {
            check_cuda(cudaMemcpyAsync(d_src[slot], src_abc.data() + ab0 * C, in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_c/H2D src");
        }
        const unsigned grid = static_cast<unsigned>((cnt + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        auth_fold_int_c_kernel<IntT><<<grid, kBlock, 0, ctx.streams[slot]>>>(
            d_src[slot], cnt, C, d_eqc, d_out[slot]);
        check_cuda(cudaGetLastError(), "fold_c/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_c/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_ab.data() + ab0, d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_c/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "fold_c/evRec");
        pending[slot] = true;
        pend_off[slot] = ab0;
        pend_cnt[slot] = cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

void cuda_auth_fold_i32_c(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_ab) {
    run_auth_fold_int_c<int32_t>(src_abc, A, B, C, eq_c, out_ab);
}

void cuda_auth_fold_i64_c(std::span<const int64_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_ab) {
    run_auth_fold_int_c<int64_t>(src_abc, A, B, C, eq_c, out_ab);
}

void cuda_auth_fold_ext_b(std::span<const ExtField> src_ab,
                          uint32_t A,
                          uint32_t B,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_a) {
    if (A == 0U || B == 0U) return;
    ARCHZKP_CHECK(src_ab.size() == static_cast<size_t>(A) * B);
    ARCHZKP_CHECK(eq_b.size() == B && out_a.size() == A);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const size_t row_bytes = static_cast<size_t>(B) * sizeof(ExtField);
    const uint32_t a_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / row_bytes));
    const uint32_t a_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / sizeof(ExtField)));
    const uint32_t a_alloc = std::min<uint32_t>(A, std::min<uint32_t>(a_lim_in, a_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(a_alloc) * row_bytes;
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * sizeof(ExtField);
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(B);
    ExtField* d_src[2] = {ba.take<ExtField>(static_cast<size_t>(a_alloc) * B),
                          ba.take<ExtField>(static_cast<size_t>(a_alloc) * B)};
    ExtField* d_out[2] = {ba.take<ExtField>(a_alloc), ba.take<ExtField>(a_alloc)};

    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_ext_b/H2D eq_b");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_ext_b/sync eq_b");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_ext_b/evSync");
        if (use_pinned) {
            std::memcpy(out_a.data() + pend_a0[slot], ctx.h_pin_out0[slot],
                        static_cast<size_t>(pend_cnt[slot]) * sizeof(ExtField));
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        const size_t in_b = static_cast<size_t>(a_cnt) * row_bytes;
        const size_t out_b = static_cast<size_t>(a_cnt) * sizeof(ExtField);
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     src_ab.data() + static_cast<size_t>(a0) * B, in_b);
            check_cuda(cudaMemcpyAsync(d_src[slot], ctx.h_pin_in[slot], in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_ext_b/H2D src");
        } else {
            check_cuda(cudaMemcpyAsync(d_src[slot], src_ab.data() + static_cast<size_t>(a0) * B,
                                       in_b, cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_ext_b/H2D src");
        }
        const unsigned grid = (a_cnt + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_kernel<<<grid, kBlock, 0, ctx.streams[slot]>>>(
            d_src[slot], a_cnt, B, d_eqb, d_out[slot]);
        check_cuda(cudaGetLastError(), "fold_ext_b/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_ext_b/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_a.data() + a0, d_out[slot], out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_ext_b/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "fold_ext_b/evRec");
        pending[slot] = true;
        pend_a0[slot] = a0;
        pend_cnt[slot] = a_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

namespace {
struct GpuLinPmmAsyncStateImpl {
    DeviceBuf<uint8_t> dev_buf;
    cudaStream_t stream = nullptr;
    const uint8_t* pinned_out = nullptr;
    void* host_out = nullptr;
    size_t out_bytes = 0ULL;
    bool active = false;
};
}  // namespace

GpuLinPmmAsyncState::~GpuLinPmmAsyncState() {
    release();
}

void GpuLinPmmAsyncState::release() noexcept {
    if (impl != nullptr) {
        auto* st = static_cast<GpuLinPmmAsyncStateImpl*>(impl);
        impl = nullptr;
        if (st->active && st->stream != nullptr) {
            (void)cudaStreamSynchronize(st->stream);
            st->active = false;
        }
        delete st;
    }
}

bool cuda_compute_lin_p_mm_from_cache_begin(const GpuLinBarCache& cache,
                                            uint32_t I_mm,
                                            uint32_t D,
                                            std::span<const uint32_t> src_X,
                                            std::span<const uint32_t> wid,
                                            std::span<ExtField> out_p_mm,
                                            GpuLinPmmAsyncState& state_out,
                                            std::span<const uint32_t> active_mm_ids) {
    state_out.release();
    if (!cache.has_x_bar() || !cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_D != D || ci->w_D != D) return false;
    if (I_mm == 0U) return true;
    ARCHZKP_CHECK(src_X.size() == I_mm && wid.size() == I_mm && out_p_mm.size() == I_mm);

    const bool use_act = !active_mm_ids.empty() && active_mm_ids.size() < I_mm;
    const uint32_t n_eff = use_act ? static_cast<uint32_t>(active_mm_ids.size()) : I_mm;
    const size_t idx_b = static_cast<size_t>(I_mm) * sizeof(uint32_t);
    const size_t act_b = use_act ? active_mm_ids.size_bytes() : 0ULL;
    const size_t in_total_b = align256(idx_b) + align256(idx_b) + (use_act ? align256(act_b) : 0ULL);
    const size_t out_b = static_cast<size_t>(I_mm) * sizeof(ExtField);
    const size_t need_dev = in_total_b + align256(out_b);
    if (cuda_pools_free_vram_bytes() < need_dev + (64ULL << 20)) return false;

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    auto st_impl = std::make_unique<GpuLinPmmAsyncStateImpl>();
    if (!try_cuda_alloc(&st_impl->dev_buf.ptr, need_dev, "pmm_async/alloc")) return false;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_pin_in = (in_total_b <= PoolsGpuContext::kMaxPinInBytes);
    const bool use_pin_out = (out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pin_in) ctx.ensure_pin_in(in_total_b);
    if (use_pin_out) ctx.ensure_pin_out0(out_b);

    BumpAlloc ba{st_impl->dev_buf.get(), 0ULL};
    uint32_t* d_sx = ba.take<uint32_t>(I_mm);
    uint32_t* d_wid = ba.take<uint32_t>(I_mm);
    uint32_t* d_act = use_act ? ba.take<uint32_t>(active_mm_ids.size()) : nullptr;
    ExtField* d_out = ba.take<ExtField>(I_mm);

    const auto st = ctx.streams[0];
    if (use_pin_in) {
        uint8_t* h_in = ctx.h_pin_in[0];
        std::memcpy(h_in, src_X.data(), idx_b);
        std::memcpy(h_in + align256(idx_b), wid.data(), idx_b);
        if (use_act) {
            std::memcpy(h_in + 2ULL * align256(idx_b), active_mm_ids.data(), act_b);
        }
        check_cuda(cudaMemcpyAsync(st_impl->dev_buf.get(), h_in, in_total_b,
                                   cudaMemcpyHostToDevice, st), "pmm_async/H2D pinned");
    } else {
        check_cuda(cudaMemcpyAsync(d_sx, src_X.data(), idx_b, cudaMemcpyHostToDevice, st), "pmm_async/H2D sx");
        check_cuda(cudaMemcpyAsync(d_wid, wid.data(), idx_b, cudaMemcpyHostToDevice, st), "pmm_async/H2D wid");
        if (use_act) {
            check_cuda(cudaMemcpyAsync(d_act, active_mm_ids.data(), act_b,
                                       cudaMemcpyHostToDevice, st), "pmm_async/H2D act");
        }
    }
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    if (use_act) {
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "pmm_async/zero");
        const unsigned grid = (n_eff + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        gather_and_dot_mm_bars_active_kernel<<<grid, kBlock, 0, st>>>(
            ci->d_x_bar, ci->d_w_bar, d_sx, d_wid, d_act, n_eff, D, d_out);
    } else {
        const unsigned grid = (I_mm + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        gather_and_dot_mm_bars_kernel<<<grid, kBlock, 0, st>>>(
            ci->d_x_bar, ci->d_w_bar, d_sx, d_wid, I_mm, D, d_out);
    }
    check_cuda(cudaGetLastError(), "pmm_async/launch");
    if (use_pin_out) {
        check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[0], d_out, out_b,
                                   cudaMemcpyDeviceToHost, st), "pmm_async/D2H pinned");
        st_impl->pinned_out = ctx.h_pin_out0[0];
        st_impl->host_out = static_cast<void*>(out_p_mm.data());
        st_impl->out_bytes = out_b;
    } else {
        check_cuda(cudaMemcpyAsync(out_p_mm.data(), d_out, out_b,
                                   cudaMemcpyDeviceToHost, st), "pmm_async/D2H");
    }
    st_impl->stream = st;
    st_impl->active = true;
    state_out.impl = st_impl.release();
    guard.active = false;
    return true;
}

void cuda_compute_lin_p_mm_from_cache_end(GpuLinPmmAsyncState& state) {
    if (state.impl == nullptr) return;
    std::unique_ptr<GpuLinPmmAsyncStateImpl> st(static_cast<GpuLinPmmAsyncStateImpl*>(state.impl));
    state.impl = nullptr;
    if (st->active) {
        st->active = false;
        check_cuda(cudaStreamSynchronize(st->stream), "pmm_async/sync");
        if (st->pinned_out != nullptr && st->host_out != nullptr && st->out_bytes != 0ULL) {
            parallel_host_memcpy_omp(st->host_out, st->pinned_out, st->out_bytes);
        }
    }
}

bool cuda_compute_lin_p_mm_from_cache(const GpuLinBarCache& cache,
                                      uint32_t I_mm,
                                      uint32_t D,
                                      std::span<const uint32_t> src_X,
                                      std::span<const uint32_t> wid,
                                      std::span<ExtField> out_p_mm,
                                      std::span<const uint32_t> active_mm_ids) {
    if (!cache.has_x_bar() || !cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_D != D || ci->w_D != D) return false;
    if (I_mm == 0U) return true;
    ARCHZKP_CHECK(src_X.size() == I_mm && wid.size() == I_mm && out_p_mm.size() == I_mm);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_act = !active_mm_ids.empty() && active_mm_ids.size() < I_mm;
    const uint32_t n_eff = use_act ? static_cast<uint32_t>(active_mm_ids.size()) : I_mm;
    const size_t out_b = static_cast<size_t>(I_mm) * sizeof(ExtField);
    const size_t need_dev = 2ULL * align256(static_cast<size_t>(I_mm) * sizeof(uint32_t)) +
                            align256(out_b) +
                            (use_act ? align256(active_mm_ids.size_bytes()) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    uint32_t* d_sx = ba.take<uint32_t>(I_mm);
    uint32_t* d_wid = ba.take<uint32_t>(I_mm);
    ExtField* d_out = ba.take<ExtField>(I_mm);
    uint32_t* d_act = use_act ? ba.take<uint32_t>(active_mm_ids.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_sx, src_X.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, st), "pmm/H2D sx");
    check_cuda(cudaMemcpyAsync(d_wid, wid.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, st), "pmm/H2D wid");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    if (use_act) {
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "pmm/zero");
        check_cuda(cudaMemcpyAsync(d_act, active_mm_ids.data(), active_mm_ids.size_bytes(),
                                   cudaMemcpyHostToDevice, st), "pmm/H2D act");
        const unsigned grid = (n_eff + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        gather_and_dot_mm_bars_active_kernel<<<grid, kBlock, 0, st>>>(
            ci->d_x_bar, ci->d_w_bar, d_sx, d_wid, d_act, n_eff, D, d_out);
    } else {
        const unsigned grid = (I_mm + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        gather_and_dot_mm_bars_kernel<<<grid, kBlock, 0, st>>>(
            ci->d_x_bar, ci->d_w_bar, d_sx, d_wid, I_mm, D, d_out);
    }
    check_cuda(cudaGetLastError(), "pmm/launch");
    check_cuda(cudaMemcpyAsync(out_p_mm.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, st), "pmm/D2H");
    check_cuda(cudaStreamSynchronize(st), "pmm/sync");
    guard.active = false;
    return true;
}

bool cuda_retain_lin_mm_bars(const GpuLinBarCache& folds,
                            std::span<const uint32_t> src_X,
                            std::span<const uint32_t> wid,
                            uint32_t D,
                            uint64_t min_headroom_bytes,
                            GpuLinBarCache& bars) {
    if (!folds.has_x_bar() || !folds.has_w_bar() || src_X.empty()) return false;
    ARCHZKP_CHECK(src_X.size() == wid.size() && &folds != &bars);
    const auto& src = *static_cast<const GpuLinBarCacheImpl*>(folds.impl);
    ARCHZKP_CHECK(src.x_D == D && src.w_D == D);
    const size_t elems = wid.size() * D;
    const size_t bytes = 2ULL * elems * sizeof(ExtField);
    const size_t need = bytes + 2ULL * wid.size_bytes() + min_headroom_bytes;
    if (cuda_pools_free_vram_bytes() < need) {
        if (cuda_iop_effective_free_vram_bytes() < need) return false;
        cuda_iop_release_device_scratch();
        if (cuda_pools_free_vram_bytes() < need) return false;
    }

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    GpuLinBarCache result;
    auto* dst = new GpuLinBarCacheImpl();
    result.impl = dst;
    DeviceBuf<uint32_t> d_rows;
    PoolsStreamSyncGuard guard{ctx};
    if (cudaMalloc(&dst->mm_bars.ptr, bytes) != cudaSuccess ||
        cudaMalloc(&d_rows.ptr, 2ULL * wid.size_bytes()) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const auto st = ctx.streams[0];
    auto* d_wid = d_rows.get() + wid.size();
    check_cuda(cudaMemcpyAsync(d_rows.get(), src_X.data(), src_X.size_bytes(),
                               cudaMemcpyHostToDevice, st), "mm_bars/H2D src_X");
    check_cuda(cudaMemcpyAsync(d_wid, wid.data(), wid.size_bytes(),
                               cudaMemcpyHostToDevice, st), "mm_bars/H2D wid");
    constexpr unsigned kBlock = 256U;
    const unsigned grid = static_cast<unsigned>((elems + kBlock - 1ULL) / kBlock);
    gather_mm_bar_kernel<<<grid, kBlock, 0, st>>>(src.d_x_bar, d_rows.get(), D, elems, dst->mm_bars.get());
    check_cuda(cudaGetLastError(), "mm_bars/gather u_bar");
    gather_mm_bar_kernel<<<grid, kBlock, 0, st>>>(src.d_w_bar, d_wid, D, elems, dst->mm_bars.get() + elems);
    check_cuda(cudaGetLastError(), "mm_bars/gather w_bar");
    check_cuda(cudaStreamSynchronize(st), "mm_bars/sync");
    guard.active = false;
    dst->mm_bar_elems = elems;
    bars = std::move(result);
    return true;
}

bool cuda_register_lin_mm_bars(const GpuLinBarCache& bars,
                              std::span<const ExtField> u_bar,
                              std::span<const ExtField> w_bar,
                              ScopedGpuTreeDataCache& cache) {
    if (!bars.has_mm_bars()) return false;
    const auto& src = *static_cast<const GpuLinBarCacheImpl*>(bars.impl);
    ARCHZKP_CHECK(u_bar.size() == src.mm_bar_elems && w_bar.size() == src.mm_bar_elems);
    cache.register_external_ext(u_bar, src.mm_bars.get());
    cache.register_external_ext(w_bar, src.mm_bars.get() + src.mm_bar_elems);
    return true;
}

bool cuda_fold_x_tilde_from_cache(const GpuLinBarCache& cache,
                                  uint32_t S_cap,
                                  uint32_t D,
                                  std::span<const ExtField> eq_k,
                                  std::span<ExtField> out_x_tilde,
                                  std::span<const uint32_t> active_ids) {
    if (!cache.has_x_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_S != S_cap || ci->x_D != D) return false;
    if (S_cap == 0U) return true;
    ARCHZKP_CHECK(eq_k.size() == D && out_x_tilde.size() == S_cap);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_act = !active_ids.empty() && active_ids.size() < S_cap;
    const size_t out_b = static_cast<size_t>(S_cap) * sizeof(ExtField);
    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(out_b) +
                            (use_act ? align256(active_ids.size_bytes()) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(S_cap);
    uint32_t* d_act = use_act ? ba.take<uint32_t>(active_ids.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "xtilde/H2D eq_k");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    if (use_act) {
        const uint32_t n_act = static_cast<uint32_t>(active_ids.size());
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "xtilde/zero");
        check_cuda(cudaMemcpyAsync(d_act, active_ids.data(), active_ids.size_bytes(),
                                   cudaMemcpyHostToDevice, st), "xtilde/H2D act");
        const unsigned grid = (n_act + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_active_kernel<<<grid, kBlock, 0, st>>>(ci->d_x_bar, d_act, n_act, D, d_eqk, d_out);
    } else {
        const unsigned grid = (S_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_kernel<<<grid, kBlock, 0, st>>>(ci->d_x_bar, S_cap, D, d_eqk, d_out);
    }
    check_cuda(cudaGetLastError(), "xtilde/launch");
    check_cuda(cudaMemcpyAsync(out_x_tilde.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, st), "xtilde/D2H");
    check_cuda(cudaStreamSynchronize(st), "xtilde/sync");
    guard.active = false;
    return true;
}

bool cuda_fold_wb_tilde_from_cache(const GpuLinBarCache& cache,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<ExtField> out_wb_tilde,
                                   std::span<const uint32_t> nonzero_blocks) {
    if (!cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->w_R != R_cap || ci->w_D != D) return false;
    if (R_cap == 0U) return true;
    ARCHZKP_CHECK(eq_k.size() == D && out_wb_tilde.size() == R_cap);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_nz = !nonzero_blocks.empty() && nonzero_blocks.size() < R_cap;
    const size_t out_b = static_cast<size_t>(R_cap) * sizeof(ExtField);
    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(out_b) +
                            (use_nz ? align256(nonzero_blocks.size_bytes()) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(R_cap);
    uint32_t* d_nz = use_nz ? ba.take<uint32_t>(nonzero_blocks.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "wbtilde/H2D eq_k");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    if (use_nz) {
        const uint32_t n_nz = static_cast<uint32_t>(nonzero_blocks.size());
        check_cuda(cudaMemsetAsync(d_out, 0, out_b, st), "wbtilde/zero");
        check_cuda(cudaMemcpyAsync(d_nz, nonzero_blocks.data(), nonzero_blocks.size_bytes(),
                                   cudaMemcpyHostToDevice, st), "wbtilde/H2D nz");
        const unsigned grid = (n_nz + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_active_kernel<<<grid, kBlock, 0, st>>>(ci->d_w_bar, d_nz, n_nz, D, d_eqk, d_out);
    } else {
        const unsigned grid = (R_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_kernel<<<grid, kBlock, 0, st>>>(ci->d_w_bar, R_cap, D, d_eqk, d_out);
    }
    check_cuda(cudaGetLastError(), "wbtilde/launch");
    check_cuda(cudaMemcpyAsync(out_wb_tilde.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, st), "wbtilde/D2H");
    check_cuda(cudaStreamSynchronize(st), "wbtilde/sync");
    guard.active = false;
    return true;
}

bool cuda_fold_tree3_from_cache(const GpuLinBarCache& cache,
                                uint32_t S_cap,
                                uint32_t R_cap,
                                uint32_t D,
                                std::span<const ExtField> eq_k,
                                std::span<ExtField> out_x_tilde,
                                std::span<ExtField> out_wb_tilde,
                                std::span<const uint32_t> active_drawer_ids,
                                std::span<const uint32_t> nonzero_w_blocks) {
    if (!cache.has_x_bar() || !cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_S != S_cap || ci->x_D != D || ci->w_R != R_cap || ci->w_D != D) return false;
    ARCHZKP_CHECK(eq_k.size() == D && out_x_tilde.size() == S_cap && out_wb_tilde.size() == R_cap);
    if (S_cap == 0U && R_cap == 0U) return true;

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    const bool use_act_x = !active_drawer_ids.empty() && active_drawer_ids.size() < S_cap;
    const bool use_nz_w = !nonzero_w_blocks.empty() && nonzero_w_blocks.size() < R_cap;
    const size_t out_x_b = static_cast<size_t>(S_cap) * sizeof(ExtField);
    const size_t out_w_b = static_cast<size_t>(R_cap) * sizeof(ExtField);
    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(out_x_b) + align256(out_w_b) +
                            (use_act_x ? align256(active_drawer_ids.size_bytes()) : 0ULL) +
                            (use_nz_w ? align256(nonzero_w_blocks.size_bytes()) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_out_x = ba.take<ExtField>(S_cap);
    ExtField* d_out_w = ba.take<ExtField>(R_cap);
    uint32_t* d_act_x = use_act_x ? ba.take<uint32_t>(active_drawer_ids.size()) : nullptr;
    uint32_t* d_nz_w = use_nz_w ? ba.take<uint32_t>(nonzero_w_blocks.size()) : nullptr;

    const auto st = ctx.streams[0];
    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, st), "tree3/H2D eq_k");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;

    if (S_cap > 0U) {
        if (use_act_x) {
            const uint32_t n_act = static_cast<uint32_t>(active_drawer_ids.size());
            check_cuda(cudaMemsetAsync(d_out_x, 0, out_x_b, st), "tree3/zero x");
            check_cuda(cudaMemcpyAsync(d_act_x, active_drawer_ids.data(), active_drawer_ids.size_bytes(),
                                       cudaMemcpyHostToDevice, st), "tree3/H2D act_x");
            const unsigned grid = (n_act + kWarpsPerBlock - 1U) / kWarpsPerBlock;
            auth_fold_ext_b_active_kernel<<<grid, kBlock, 0, st>>>(ci->d_x_bar, d_act_x, n_act, D, d_eqk, d_out_x);
        } else {
            const unsigned grid = (S_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
            auth_fold_ext_b_kernel<<<grid, kBlock, 0, st>>>(ci->d_x_bar, S_cap, D, d_eqk, d_out_x);
        }
        check_cuda(cudaGetLastError(), "tree3/launch x");
        check_cuda(cudaMemcpyAsync(out_x_tilde.data(), d_out_x, out_x_b,
                                   cudaMemcpyDeviceToHost, st), "tree3/D2H x");
    }
    if (R_cap > 0U) {
        if (use_nz_w) {
            const uint32_t n_nz = static_cast<uint32_t>(nonzero_w_blocks.size());
            check_cuda(cudaMemsetAsync(d_out_w, 0, out_w_b, st), "tree3/zero w");
            check_cuda(cudaMemcpyAsync(d_nz_w, nonzero_w_blocks.data(), nonzero_w_blocks.size_bytes(),
                                       cudaMemcpyHostToDevice, st), "tree3/H2D nz_w");
            const unsigned grid = (n_nz + kWarpsPerBlock - 1U) / kWarpsPerBlock;
            auth_fold_ext_b_active_kernel<<<grid, kBlock, 0, st>>>(ci->d_w_bar, d_nz_w, n_nz, D, d_eqk, d_out_w);
        } else {
            const unsigned grid = (R_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
            auth_fold_ext_b_kernel<<<grid, kBlock, 0, st>>>(ci->d_w_bar, R_cap, D, d_eqk, d_out_w);
        }
        check_cuda(cudaGetLastError(), "tree3/launch w");
        check_cuda(cudaMemcpyAsync(out_wb_tilde.data(), d_out_w, out_w_b,
                                   cudaMemcpyDeviceToHost, st), "tree3/D2H w");
    }
    check_cuda(cudaStreamSynchronize(st), "tree3/sync");
    guard.active = false;
    return true;
}

template <typename X>
static bool auth_fold_x_logit_t_device(const X* d_x_sub,
                                     uint32_t B_V,
                                     uint32_t T,
                                     uint32_t D,
                                     uint32_t V_tok,
                                     std::span<const ExtField> eq_bv,
                                     std::span<const ExtField> eq_lc,
                                     std::span<ExtField> out_t) {
    if (B_V == 0U || T == 0U || D == 0U) return true;
    if (d_x_sub == nullptr) return false;
    ARCHZKP_CHECK(eq_bv.size() == B_V && eq_lc.size() == D && out_t.size() == T);

    const size_t need_dev = align256(static_cast<size_t>(B_V) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(T) * sizeof(ExtField));
    auto& ctx = pools_ctx();
    const size_t eff_free = cuda_pools_free_vram_bytes() +
                            ((ctx.scratch_in_use_depth == 0U && need_dev <= PoolsGpuContext::kMaxRetainScratchBytes)
                                 ? ctx.d_scratch_cap
                                 : 0ULL);
    if (eff_free < need_dev + (64ULL << 20)) {
        return false;
    }

    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    PoolsStreamSyncGuard guard{ctx};

    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    ExtField* d_eqbv = ba.take<ExtField>(B_V);
    ExtField* d_eqlc = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(T);

    check_cuda(cudaMemcpyAsync(d_eqbv, eq_bv.data(), static_cast<size_t>(B_V) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog_fp/H2D bv");
    check_cuda(cudaMemcpyAsync(d_eqlc, eq_lc.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog_fp/H2D lc");
    if constexpr (std::is_same_v<X, Fp>) {
        auth_fold_x_logit_t_dev_fp_kernel<<<T, 256U, 0, ctx.streams[0]>>>(
            d_x_sub, B_V, T, D, V_tok, d_eqbv, d_eqlc, d_out);
    } else {
        auth_fold_x_logit_t_kernel<<<T, 256U, 0, ctx.streams[0]>>>(
            d_x_sub, 0U, B_V, T, D, V_tok, d_eqbv, d_eqlc, d_out, 0U);
    }
    check_cuda(cudaGetLastError(), "xlog_fp/launch");
    check_cuda(cudaMemcpyAsync(out_t.data(), d_out, static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "xlog_fp/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "xlog_fp/sync");
    guard.active = false;
    return true;
}

bool cuda_auth_fold_x_logit_t_dev_fp(const Fp* x, uint32_t B_V, uint32_t T, uint32_t D, uint32_t V_tok,
                                     std::span<const ExtField> eq_bv, std::span<const ExtField> eq_lc,
                                     std::span<ExtField> out) {
    return auth_fold_x_logit_t_device(x, B_V, T, D, V_tok, eq_bv, eq_lc, out);
}

bool cuda_auth_fold_x_logit_t_dev_i32(const int32_t* x, uint32_t B_V, uint32_t T, uint32_t D, uint32_t V_tok,
                                     std::span<const ExtField> eq_bv, std::span<const ExtField> eq_lc,
                                     std::span<ExtField> out) {
    return auth_fold_x_logit_t_device(x, B_V, T, D, V_tok, eq_bv, eq_lc, out);
}

bool cuda_auth_fold_x_logit_t(std::span<const int32_t> x_sub_btd,
                              uint32_t B_V,
                              uint32_t T,
                              uint32_t D,
                              uint32_t V_tok,
                              std::span<const ExtField> eq_bv,
                              std::span<const ExtField> eq_lc,
                              std::span<ExtField> out_t) {
    if (B_V == 0U || T == 0U || D == 0U) return true;
    const size_t total = static_cast<size_t>(B_V) * T * D;
    ARCHZKP_CHECK(x_sub_btd.size() == total);
    ARCHZKP_CHECK(eq_bv.size() == B_V && eq_lc.size() == D && out_t.size() == T);

    const uint32_t num_slots = (B_V >= 2U) ? 2U : 1U;
    const size_t meta_bytes = align256(static_cast<size_t>(B_V) * sizeof(ExtField)) +
                              align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                              static_cast<size_t>(num_slots) * align256(static_cast<size_t>(T) * sizeof(ExtField));
    const size_t one_b_elems = static_cast<size_t>(T) * D;
    const size_t one_b_bytes = one_b_elems * sizeof(int32_t);
    const size_t min_need = meta_bytes + static_cast<size_t>(num_slots) * align256(one_b_bytes);

    auto& ctx = pools_ctx();
    const size_t eff_free = cuda_pools_free_vram_bytes() +
                            ((ctx.scratch_in_use_depth == 0U && min_need <= PoolsGpuContext::kMaxRetainScratchBytes)
                                 ? ctx.d_scratch_cap
                                 : 0ULL);
    if (eff_free < min_need + (256ULL << 20)) {
        return false;
    }

    const size_t avail_per_slot = (eff_free - meta_bytes - (256ULL << 20)) / static_cast<size_t>(num_slots);
    const size_t retain_per_slot =
        (PoolsGpuContext::kMaxRetainScratchBytes > meta_bytes)
            ? ((PoolsGpuContext::kMaxRetainScratchBytes - meta_bytes) / static_cast<size_t>(num_slots))
            : align256(one_b_bytes);
    const size_t total_x_bytes = static_cast<size_t>(B_V) * one_b_bytes;
    constexpr size_t kPipeTargetChunk = 16ULL * 1024ULL * 1024ULL;
    const size_t soft_cap = (num_slots == 2U && total_x_bytes > (4ULL << 20))
                                ? std::min<size_t>(PoolsGpuContext::kMaxPinInBytes, kPipeTargetChunk)
                                : PoolsGpuContext::kMaxPinInBytes;
    const size_t slot_budget = std::min<size_t>(
        avail_per_slot,
        std::max<size_t>(align256(one_b_bytes), std::min<size_t>(retain_per_slot, soft_cap)));
    const uint32_t b_chunk = static_cast<uint32_t>(
        std::clamp<size_t>(slot_budget / one_b_bytes, 1ULL, static_cast<size_t>(B_V)));
    const uint32_t eff_slots = (B_V > b_chunk) ? num_slots : 1U;
    const size_t chunk_elems = static_cast<size_t>(b_chunk) * one_b_elems;
    const size_t chunk_bytes = chunk_elems * sizeof(int32_t);
    const bool use_pinned = (chunk_bytes <= PoolsGpuContext::kMaxPinInBytes);
    const size_t eff_meta_bytes = align256(static_cast<size_t>(B_V) * sizeof(ExtField)) +
                                  align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                                  static_cast<size_t>(eff_slots) * align256(static_cast<size_t>(T) * sizeof(ExtField));
    const size_t need_dev = eff_meta_bytes + static_cast<size_t>(eff_slots) * align256(chunk_bytes);

    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    std::vector<ExtField> out1;
    PoolsStreamSyncGuard guard{ctx};
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_bytes);
    }

    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow, scratch_guard), 0ULL};
    int32_t* d_x[2] = {ba.take<int32_t>(chunk_elems),
                       (eff_slots == 2U) ? ba.take<int32_t>(chunk_elems) : nullptr};
    ExtField* d_eqbv = ba.take<ExtField>(B_V);
    ExtField* d_eqlc = ba.take<ExtField>(D);
    ExtField* d_out_slot[2] = {ba.take<ExtField>(T),
                               (eff_slots == 2U) ? ba.take<ExtField>(T) : nullptr};

    check_cuda(cudaMemcpyAsync(d_eqbv, eq_bv.data(), static_cast<size_t>(B_V) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog/H2D bv");
    check_cuda(cudaMemcpyAsync(d_eqlc, eq_lc.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog/H2D lc");
    if (eff_slots == 2U) {
        check_cuda(cudaEventRecord(ctx.done_ev[0], ctx.streams[0]), "xlog/evEq");
        check_cuda(cudaStreamWaitEvent(ctx.streams[1], ctx.done_ev[0], 0), "xlog/waitEq");
    }

    bool used_slot[2] = {false, false};
    bool pending[2] = {false, false};
    int slot = 0;
    for (uint32_t b_off = 0U; b_off < B_V; b_off += b_chunk) {
        if (pending[slot]) {
            check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "xlog/evSync");
            pending[slot] = false;
        }
        const uint32_t b_cnt = std::min<uint32_t>(b_chunk, B_V - b_off);
        const size_t cur_bytes = static_cast<size_t>(b_cnt) * one_b_bytes;
        const int32_t* h_src = x_sub_btd.data() + static_cast<size_t>(b_off) * one_b_elems;
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot], h_src, cur_bytes);
            check_cuda(cudaMemcpyAsync(d_x[slot], ctx.h_pin_in[slot], cur_bytes,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "xlog/H2D x");
        } else {
            check_cuda(cudaMemcpyAsync(d_x[slot], h_src, cur_bytes,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "xlog/H2D x");
        }
        auth_fold_x_logit_t_kernel<<<T, 256U, 0, ctx.streams[slot]>>>(
            d_x[slot], b_off, b_cnt, T, D, V_tok, d_eqbv, d_eqlc, d_out_slot[slot],
            used_slot[slot] ? 1U : 0U);
        check_cuda(cudaGetLastError(), "xlog/launch");
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "xlog/evRec");
        used_slot[slot] = true;
        pending[slot] = true;
        if (eff_slots == 2U) {
            slot ^= 1;
        }
    }

    if (!used_slot[1]) {
        check_cuda(cudaMemcpyAsync(out_t.data(), d_out_slot[0], static_cast<size_t>(T) * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.streams[0]), "xlog/D2H");
        check_cuda(cudaStreamSynchronize(ctx.streams[0]), "xlog/sync");
    } else {
        out1.resize(T);
        check_cuda(cudaMemcpyAsync(out_t.data(), d_out_slot[0], static_cast<size_t>(T) * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.streams[0]), "xlog/D2H0");
        check_cuda(cudaMemcpyAsync(out1.data(), d_out_slot[1], static_cast<size_t>(T) * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.streams[1]), "xlog/D2H1");
        check_cuda(cudaStreamSynchronize(ctx.streams[0]), "xlog/sync0");
        check_cuda(cudaStreamSynchronize(ctx.streams[1]), "xlog/sync1");
        for (uint32_t t = 0U; t < T; ++t) {
            out_t[t] += out1[t];
        }
    }
    guard.active = false;
    return true;
}

namespace {

struct AttnQkDeviceFolds {
    ExtField* qlo;
    ExtField* qhi;
    ExtField* kcur;
    ExtField* krev;
};

constexpr unsigned kAttnEvalMaxBlocks = 512U;
constexpr unsigned kAttnAbBlock = 256U;
constexpr size_t kAttnAbCpuTailPairs = 16384ULL;
using AttnRoundCommit = std::function<ExtField(uint32_t, const std::array<ExtField, 4>&)>;

unsigned attn_ab_grid(size_t n) noexcept {
    return static_cast<unsigned>((n + kAttnAbBlock - 1ULL) / kAttnAbBlock);
}

unsigned attn_ab_eval_blocks(size_t pairs) noexcept {
    return std::min(attn_ab_grid(pairs), kAttnEvalMaxBlocks);
}

size_t attn_ab_scratch_bytes(size_t hth, size_t ht, uint32_t Th) noexcept {
    const size_t eval_elems = 4ULL * attn_ab_eval_blocks(hth);
    return 4ULL * (align256(hth * sizeof(ExtField)) + align256((hth / 2ULL) * sizeof(ExtField))) +
           2ULL * align256(ht * sizeof(ExtField)) +
           2ULL * align256(eval_elems * sizeof(ExtField)) +
           align256(4ULL * sizeof(ExtField)) + align256(static_cast<size_t>(Th) * sizeof(ExtField));
}

AttnQkDeviceFolds fold_attn_qk_ab(uint32_t H,
                                 uint32_t T,
                                 uint32_t l_D,
                                 std::span<const ExtField> eq_a,
                                 std::span<const ExtField> eq_b,
                                 const ExtField* d_eqh,
                                 ExtField* d_eqa,
                                 ExtField* d_eqb,
                                 AttnQkDeviceFolds cur,
                                 AttnQkDeviceFolds next,
                                 BumpAlloc scratch,
                                 const AttnRoundCommit& commit_round,
                                 AttnQkTriFoldedAb& ab,
                                 PoolsGpuContext& ctx) {
    const uint32_t Th = T / 2U;
    const uint32_t l_T = host_log2_pow2(T);
    const uint32_t l_Th = l_T - 1U;
    const size_t hth = static_cast<size_t>(H) * Th;
    const size_t ht = static_cast<size_t>(H) * T;

    // Reuse phase 1's int32 inputs for the compact work arrays after the c-rounds.
    struct Summary { ExtField* sums; ExtField* diag; };
    Summary lo{scratch.take<ExtField>(hth), scratch.take<ExtField>(hth)};
    Summary hi{scratch.take<ExtField>(hth), scratch.take<ExtField>(hth)};
    Summary next_lo{scratch.take<ExtField>(hth / 2ULL), scratch.take<ExtField>(hth / 2ULL)};
    Summary next_hi{scratch.take<ExtField>(hth / 2ULL), scratch.take<ExtField>(hth / 2ULL)};
    ExtField* d_alo = scratch.take<ExtField>(ht);
    ExtField* d_ahi = scratch.take<ExtField>(ht);
    const size_t eval_elems = 4ULL * attn_ab_eval_blocks(hth);
    ExtField* d_lo = scratch.take<ExtField>(eval_elems);
    ExtField* d_hi = scratch.take<ExtField>(eval_elems);
    ExtField* d_eval = scratch.take<ExtField>(4U);
    ExtField* d_ile = scratch.take<ExtField>(Th);

    std::vector<ExtField> a_eq(eq_a.begin(), eq_a.end());
    std::vector<ExtField> b_eq(eq_b.begin(), eq_b.end());
    std::vector<ExtField> r_b(l_T);
    std::vector<ExtField> ile(Th);
    std::array<ExtField, 4> f_ev{};
    PoolsStreamSyncGuard guard{ctx};
    const cudaStream_t st = ctx.streams[0];
    constexpr unsigned kBlock = kAttnAbBlock;
    auto finish_round = [&](uint32_t r, unsigned blocks, const ExtField& factor) {
        attn_qk_reduce_terms_kernel<<<4U, kBlock, 0, st>>>(blocks, d_lo, d_hi, d_eval);
        check_cuda(cudaGetLastError(), "zc18/ab reduce");
        check_cuda(cudaMemcpyAsync(f_ev.data(), d_eval, sizeof(f_ev), cudaMemcpyDeviceToHost, st), "zc18/ab D2H");
        check_cuda(cudaStreamSynchronize(st), "zc18/ab round sync");
        for (auto& v : f_ev) v *= factor;
        return commit_round(r, f_ev);
    };
    auto fold_host_pairs = [](std::vector<ExtField>& v, const ExtField& g) {
        const size_t n = v.size() / 2ULL;
        for (size_t i = 0; i < n; ++i) {
            const ExtField v0 = v[2ULL * i];
            v[i] = v0 + g * (v[2ULL * i + 1ULL] - v0);
        }
        v.resize(n);
    };
    auto fold_device_pairs = [&](size_t n, const ExtField& g,
                                 ExtField*& v0, ExtField*& v1, ExtField*& next0, ExtField*& next1) {
        attn_qk_tri_phase1_ext_fold4_kernel<<<std::min(attn_ab_grid(n), 65535U), kBlock, 0, st>>>(
            0ULL, n, g, nullptr, nullptr, nullptr, nullptr, v0, next0, v1, next1);
        check_cuda(cudaGetLastError(), "zc18/ab fold pair");
        std::swap(v0, next0);
        std::swap(v1, next1);
    };

    attn_qk_seed_summary_kernel<<<attn_ab_grid(hth), kBlock, 0, st>>>(hth, Th, d_eqa, cur.qlo, lo.sums, lo.diag);
    check_cuda(cudaGetLastError(), "zc18/b seed lo");
    attn_qk_seed_summary_kernel<<<attn_ab_grid(hth), kBlock, 0, st>>>(hth, Th, d_eqa, cur.qhi, hi.sums, hi.diag);
    check_cuda(cudaGetLastError(), "zc18/b seed hi");

    for (uint32_t j = 0, cols = T; j < l_T; ++j, cols >>= 1U) {
        const uint32_t n_blk = cols >> 1U;
        const size_t pairs = static_cast<size_t>(H) * n_blk;
        if (pairs < kAttnAbCpuTailPairs) break;
        const unsigned blocks = attn_ab_eval_blocks(pairs);
        check_cuda(cudaMemcpyAsync(d_eqb, b_eq.data(), b_eq.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, st), "zc18/b eq");
        attn_qk_b_scan_kernel<true><<<attn_ab_grid(H), kBlock, 0, st>>>(H, n_blk, lo.sums, lo.diag, d_alo);
        check_cuda(cudaGetLastError(), "zc18/b scan lo");
        attn_qk_b_scan_kernel<false><<<attn_ab_grid(H), kBlock, 0, st>>>(H, n_blk, hi.sums, hi.diag, d_ahi);
        check_cuda(cudaGetLastError(), "zc18/b scan hi");
        attn_qk_contract_term_kernel<false><<<dim3(blocks, 4U), kBlock, 0, st>>>(
            pairs, cols, d_eqh, d_eqb, d_alo, cur.kcur, nullptr, false, d_lo);
        check_cuda(cudaGetLastError(), "zc18/b eval lo");
        attn_qk_contract_term_kernel<false><<<dim3(blocks, 4U), kBlock, 0, st>>>(
            pairs, cols, d_eqh, d_eqb, d_ahi, cur.krev, nullptr, false, d_hi);
        check_cuda(cudaGetLastError(), "zc18/b eval hi");
        const ExtField g = finish_round(l_D + j, blocks, ExtField::one());
        ++ab.b_rounds;
        r_b[j] = g;
        fold_host_pairs(b_eq, g);
        fold_device_pairs(pairs, g, cur.kcur, cur.krev, next.kcur, next.krev);
        if (n_blk > 1U) {
            const size_t n = pairs / 2ULL;
            attn_qk_fold_summary_kernel<<<attn_ab_grid(n), kBlock, 0, st>>>(
                n, g, lo.sums, lo.diag, next_lo.sums, next_lo.diag);
            check_cuda(cudaGetLastError(), "zc18/b fold lo");
            attn_qk_fold_summary_kernel<<<attn_ab_grid(n), kBlock, 0, st>>>(
                n, g, hi.sums, hi.diag, next_hi.sums, next_hi.diag);
            check_cuda(cudaGetLastError(), "zc18/b fold hi");
            std::swap(lo, next_lo);
            std::swap(hi, next_hi);
        }
    }

    if (ab.b_rounds < l_T) {
        const size_t n = hth >> ab.b_rounds;
        const ExtField* summary[] = {lo.sums, lo.diag, hi.sums, hi.diag};
        for (size_t i = 0; i < ab.b_summary.size(); ++i) {
            ab.b_summary[i].resize(n);
            check_cuda(cudaMemcpyAsync(ab.b_summary[i].data(), summary[i], n * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, st), "zc18/b summary D2H");
        }
        // The caller synchronizes these copies with the folded Q/K buffers.
        guard.active = false;
        return cur;
    }

    const ExtField one = ExtField::one();
    ile[0] = one;
    for (uint32_t j = 0; j < l_Th; ++j) {
        const ExtField g = r_b[j];
        const ExtField om = one - g;
        const uint32_t half = 1U << j;
        for (uint32_t a = 0; a < half; ++a) {
            ile[a + half] = om + g * ile[a];
            ile[a] *= om;
        }
    }
    const ExtField om_b_msb = one - r_b[l_Th];
    for (auto& v : ile) v *= om_b_msb;

    // The last b-round had H pairs. Every a-round has at least as many.
    for (uint32_t j = 0, cols = Th; j < l_Th; ++j, cols >>= 1U) {
        const size_t pairs = static_cast<size_t>(H) * (cols / 2U);
        const unsigned blocks = attn_ab_eval_blocks(pairs);
        const size_t bytes = static_cast<size_t>(cols) * sizeof(ExtField);
        check_cuda(cudaMemcpyAsync(d_eqa, a_eq.data(), bytes, cudaMemcpyHostToDevice, st), "zc18/a eq");
        check_cuda(cudaMemcpyAsync(d_ile, ile.data(), bytes, cudaMemcpyHostToDevice, st), "zc18/a ile");
        attn_qk_contract_term_kernel<true><<<dim3(blocks, 4U), kBlock, 0, st>>>(
            pairs, cols, d_eqh, d_eqa, d_ile, cur.qlo, cur.kcur, false, d_lo);
        check_cuda(cudaGetLastError(), "zc18/a eval lo");
        attn_qk_contract_term_kernel<true><<<dim3(blocks, 4U), kBlock, 0, st>>>(
            pairs, cols, d_eqh, d_eqa, d_ile, cur.qhi, cur.krev, true, d_hi);
        check_cuda(cudaGetLastError(), "zc18/a eval hi");
        const ExtField g = finish_round(l_D + l_T + j, blocks, b_eq[0]);
        fold_host_pairs(a_eq, g);
        fold_host_pairs(ile, g);
        fold_device_pairs(pairs, g, cur.qlo, cur.qhi, next.qlo, next.qhi);
    }
    ab.complete = true;
    ab.i_le = ile[0];
    ab.eq_ab = a_eq[0] * b_eq[0];
    // Every transfer from host scratch has completed at the last round sync.
    // The last device-only fold is ordered before the caller's endpoint D2H.
    guard.active = false;
    return cur;
}

}  // namespace

static bool attn_qk_tri_fold(uint32_t H,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> q_hat,
                             std::span<const int32_t> k_attn,
                             std::span<const ExtField> eq_h,
                             std::span<const ExtField> eq_a,
                             std::span<const ExtField> eq_b,
                             const std::function<ExtField(uint32_t, const std::array<ExtField, 4>&)>& commit_round,
                             std::vector<ExtField>& qlo_out,
                             std::vector<ExtField>& qhi_out,
                             std::vector<ExtField>& kcur_out,
                             std::vector<ExtField>& krev_out,
                             AttnQkTriFoldedAb* ab) {
    if (ab != nullptr) *ab = {};
    if (H == 0U || T < 2U || D < 2U) return false;
    const uint32_t Th = T / 2U;
    const uint32_t half_D0 = D / 2U;
    const uint32_t l_D = host_log2_pow2(D);
    const size_t htd = static_cast<size_t>(H) * T * D;
    ARCHZKP_CHECK(q_hat.size() == htd && k_attn.size() == htd);
    ARCHZKP_CHECK(eq_h.size() == H && eq_a.size() == Th && eq_b.size() == T);

    const size_t q0_elems = static_cast<size_t>(H) * Th * half_D0;
    const size_t k0_elems = static_cast<size_t>(H) * T * half_D0;
    const size_t q1_elems = std::max<size_t>(1ULL, q0_elems >> 1);
    const size_t k1_elems = std::max<size_t>(1ULL, k0_elems >> 1);
    constexpr unsigned kMaxBlocks = kAttnEvalMaxBlocks;

    const size_t need_bytes =
        2ULL * align256(htd * sizeof(int32_t)) +
        align256(static_cast<size_t>(H) * sizeof(ExtField)) +
        align256(static_cast<size_t>(Th) * sizeof(ExtField)) +
        align256(static_cast<size_t>(T) * sizeof(ExtField)) +
        align256(3ULL * kMaxBlocks * sizeof(ExtField)) +
        align256(3ULL * sizeof(ExtField)) +
        2ULL * align256(q0_elems * sizeof(ExtField)) +
        2ULL * align256(k0_elems * sizeof(ExtField)) +
        2ULL * align256(q1_elems * sizeof(ExtField)) +
        2ULL * align256(k1_elems * sizeof(ExtField));

    auto& ctx = pools_ctx();
    const size_t eff_free = cuda_pools_free_vram_bytes() +
                            ((ctx.scratch_in_use_depth == 0U && need_bytes <= PoolsGpuContext::kMaxRetainScratchBytes)
                                 ? ctx.d_scratch_cap
                                 : 0ULL);
    if (eff_free < need_bytes + (256ULL << 20)) {
        return false;
    }

    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    ScopedPoolsScratchGuard scratch_guard;
    std::array<ExtField, 4> round_evals{};
    PoolsStreamSyncGuard guard{ctx};
    cudaStream_t st = ctx.streams[0];

    BumpAlloc ba{ctx.acquire_scratch(need_bytes, overflow, scratch_guard), 0ULL};
    int32_t* d_qh = ba.take<int32_t>(htd);
    int32_t* d_ka = ba.take<int32_t>(htd);
    ExtField* d_eqh = ba.take<ExtField>(H);
    ExtField* d_eqa = ba.take<ExtField>(Th);
    ExtField* d_eqb = ba.take<ExtField>(T);
    ExtField* d_bout = ba.take<ExtField>(3ULL * kMaxBlocks);
    ExtField* d_out3 = ba.take<ExtField>(3ULL);
    ExtField* d_qlo_a = ba.take<ExtField>(q0_elems);
    ExtField* d_qhi_a = ba.take<ExtField>(q0_elems);
    ExtField* d_kcur_a = ba.take<ExtField>(k0_elems);
    ExtField* d_krev_a = ba.take<ExtField>(k0_elems);
    ExtField* d_qlo_b = ba.take<ExtField>(q1_elems);
    ExtField* d_qhi_b = ba.take<ExtField>(q1_elems);
    ExtField* d_kcur_b = ba.take<ExtField>(k1_elems);
    ExtField* d_krev_b = ba.take<ExtField>(k1_elems);

    const size_t i32_bytes = htd * sizeof(int32_t);
    if (i32_bytes <= PoolsGpuContext::kMaxPinInBytes) {
        ctx.ensure_pin_in(i32_bytes);
        parallel_host_memcpy_omp(ctx.h_pin_in[0], q_hat.data(), i32_bytes);
        check_cuda(cudaMemcpyAsync(d_qh, ctx.h_pin_in[0], i32_bytes, cudaMemcpyHostToDevice, st), "zc18/H2D qh");
        parallel_host_memcpy_omp(ctx.h_pin_in[1], k_attn.data(), i32_bytes);
        check_cuda(cudaMemcpyAsync(d_ka, ctx.h_pin_in[1], i32_bytes, cudaMemcpyHostToDevice, st), "zc18/H2D ka");
    } else {
        check_cuda(cudaMemcpyAsync(d_qh, q_hat.data(), i32_bytes, cudaMemcpyHostToDevice, st), "zc18/H2D qh");
        check_cuda(cudaMemcpyAsync(d_ka, k_attn.data(), i32_bytes, cudaMemcpyHostToDevice, st), "zc18/H2D ka");
    }
    check_cuda(cudaMemcpyAsync(d_eqh, eq_h.data(), static_cast<size_t>(H) * sizeof(ExtField), cudaMemcpyHostToDevice, st), "zc18/eqh");
    check_cuda(cudaMemcpyAsync(d_eqa, eq_a.data(), static_cast<size_t>(Th) * sizeof(ExtField), cudaMemcpyHostToDevice, st), "zc18/eqa");
    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(T) * sizeof(ExtField), cudaMemcpyHostToDevice, st), "zc18/eqb");

    const Fp fp_3 = Fp::from_raw_unchecked(3ULL);

    // Round 0
    {
        const size_t n_tasks0 = static_cast<size_t>(H) * half_D0;
        unsigned nb = 1U;
        if (Th >= 4U && n_tasks0 < 32768ULL) {
            const unsigned block_thr = (n_tasks0 <= 256ULL)
                                           ? 32U
                                           : ((n_tasks0 <= 512ULL) ? 64U
                                                                   : ((n_tasks0 <= 1024ULL) ? 128U : 256U));
            const unsigned warps_per_blk = block_thr >> 5U;
            nb = static_cast<unsigned>(
                std::min<size_t>(kMaxBlocks, (n_tasks0 + warps_per_blk - 1ULL) / warps_per_blk));
            attn_qk_tri_phase1_r0_eval_warp_kernel<<<nb, block_thr, 0, st>>>(
                H, T, Th, D, half_D0, d_qh, d_ka, d_eqh, d_eqa, d_eqb, d_bout);
        } else {
            nb = static_cast<unsigned>(std::min<size_t>(kMaxBlocks, (n_tasks0 + 255ULL) / 256ULL));
            attn_qk_tri_phase1_r0_eval_kernel<<<nb, 256U, 0, st>>>(
                H, T, Th, D, half_D0, d_qh, d_ka, d_eqh, d_eqa, d_eqb, d_bout);
        }
        check_cuda(cudaGetLastError(), "zc18/r0_eval");
        reduce_block_sums_ext3_kernel<<<1U, 256U, 0, st>>>(d_bout, nb, d_out3);
        check_cuda(cudaGetLastError(), "zc18/r0_red");
        check_cuda(cudaMemcpyAsync(round_evals.data(), d_out3, 3ULL * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/r0_D2H");
        check_cuda(cudaStreamSynchronize(st), "zc18/r0_sync");
        round_evals[3] = round_evals[2] * fp_3 - round_evals[1] * fp_3 + round_evals[0];

        const ExtField g0 = commit_round(0U, round_evals);

        const unsigned qb = static_cast<unsigned>(std::min<size_t>((q0_elems + 255ULL) / 256ULL, 65535ULL));
        const unsigned kb = static_cast<unsigned>(std::min<size_t>((k0_elems + 255ULL) / 256ULL, 65535ULL));
        attn_qk_tri_phase1_r0_fold_q_kernel<<<qb, 256U, 0, st>>>(H, T, Th, D, half_D0, g0, d_qh, d_qlo_a, d_qhi_a);
        check_cuda(cudaGetLastError(), "zc18/r0_fold_q");
        attn_qk_tri_phase1_r0_fold_k_kernel<<<kb, 256U, 0, st>>>(H, T, D, half_D0, g0, d_ka, d_kcur_a, d_krev_a);
        check_cuda(cudaGetLastError(), "zc18/r0_fold_k");
    }

    // Rounds 1 .. l_D - 1
    ExtField* cur_qlo = d_qlo_a;
    ExtField* cur_qhi = d_qhi_a;
    ExtField* cur_kcur = d_kcur_a;
    ExtField* cur_krev = d_krev_a;
    ExtField* nxt_qlo = d_qlo_b;
    ExtField* nxt_qhi = d_qhi_b;
    ExtField* nxt_kcur = d_kcur_b;
    ExtField* nxt_krev = d_krev_b;
    uint32_t cur_D = half_D0;

    for (uint32_t r = 1U; r < l_D; ++r) {
        const uint32_t next_D = cur_D >> 1U;
        const uint32_t log2_next_D = l_D - r - 1U;
        const size_t n_tasks = static_cast<size_t>(H) * next_D;
        unsigned nb = 1U;
        if (Th >= 4U && n_tasks < 32768ULL) {
            const unsigned block_thr = (n_tasks <= 256ULL)
                                           ? 32U
                                           : ((n_tasks <= 512ULL) ? 64U
                                                                  : ((n_tasks <= 1024ULL) ? 128U : 256U));
            const unsigned warps_per_blk = block_thr >> 5U;
            nb = static_cast<unsigned>(
                std::min<size_t>(kMaxBlocks, (n_tasks + warps_per_blk - 1ULL) / warps_per_blk));
            attn_qk_tri_phase1_ext_eval_warp_kernel<<<nb, block_thr, 0, st>>>(
                n_tasks, T, Th, cur_D, log2_next_D, cur_qlo, cur_qhi, cur_kcur, cur_krev, d_eqh, d_eqa, d_eqb, d_bout);
        } else {
            nb = static_cast<unsigned>(std::min<size_t>(kMaxBlocks, (n_tasks + 255ULL) / 256ULL));
            attn_qk_tri_phase1_ext_eval_kernel<<<nb, 256U, 0, st>>>(
                n_tasks, T, Th, cur_D, log2_next_D, cur_qlo, cur_qhi, cur_kcur, cur_krev, d_eqh, d_eqa, d_eqb, d_bout);
        }
        check_cuda(cudaGetLastError(), "zc18/ext_eval");
        reduce_block_sums_ext3_kernel<<<1U, 256U, 0, st>>>(d_bout, nb, d_out3);
        check_cuda(cudaGetLastError(), "zc18/ext_red");

        check_cuda(cudaMemcpyAsync(round_evals.data(), d_out3, 3ULL * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/ext_D2H");
        check_cuda(cudaStreamSynchronize(st), "zc18/ext_sync");
        round_evals[3] = round_evals[2] * fp_3 - round_evals[1] * fp_3 + round_evals[0];

        const ExtField gr = commit_round(r, round_evals);

        const size_t q_out_n = static_cast<size_t>(H) * Th * next_D;
        const size_t k_out_n = static_cast<size_t>(H) * T * next_D;
        const unsigned kb = static_cast<unsigned>(std::min<size_t>((k_out_n + 255ULL) / 256ULL, 65535ULL));
        attn_qk_tri_phase1_ext_fold4_kernel<<<kb, 256U, 0, st>>>(
            q_out_n, k_out_n, gr,
            cur_qlo, nxt_qlo, cur_qhi, nxt_qhi,
            cur_kcur, nxt_kcur, cur_krev, nxt_krev);
        check_cuda(cudaGetLastError(), "zc18/ext_fold4");

        std::swap(cur_qlo, nxt_qlo);
        std::swap(cur_qhi, nxt_qhi);
        std::swap(cur_kcur, nxt_kcur);
        std::swap(cur_krev, nxt_krev);
        cur_D = next_D;
    }
    ARCHZKP_CHECK(cur_D == 1U);

    size_t q_out = static_cast<size_t>(H) * Th;
    size_t k_out = static_cast<size_t>(H) * T;
    AttnQkDeviceFolds endpoints{cur_qlo, cur_qhi, cur_kcur, cur_krev};
    if (ab != nullptr && q_out >= kAttnAbCpuTailPairs && cuda_pools_free_vram_bytes() >= (8ULL << 30) &&
        attn_ab_scratch_bytes(q_out, k_out, Th) <= 2ULL * align256(i32_bytes)) {
        endpoints = fold_attn_qk_ab(
            H, T, l_D, eq_a, eq_b, d_eqh, d_eqa, d_eqb,
            endpoints, {nxt_qlo, nxt_qhi, nxt_kcur, nxt_krev},
            BumpAlloc{reinterpret_cast<uint8_t*>(d_qh), 0ULL}, commit_round, *ab, ctx);
        if (ab->complete) q_out = H;
        k_out >>= ab->b_rounds;
    }
    qlo_out.resize(q_out);
    qhi_out.resize(q_out);
    kcur_out.resize(k_out);
    krev_out.resize(k_out);
    check_cuda(cudaMemcpyAsync(qlo_out.data(), endpoints.qlo, q_out * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/D2H qlo");
    check_cuda(cudaMemcpyAsync(qhi_out.data(), endpoints.qhi, q_out * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/D2H qhi");
    check_cuda(cudaMemcpyAsync(kcur_out.data(), endpoints.kcur, k_out * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/D2H kcur");
    check_cuda(cudaMemcpyAsync(krev_out.data(), endpoints.krev, k_out * sizeof(ExtField), cudaMemcpyDeviceToHost, st), "zc18/D2H krev");
    check_cuda(cudaStreamSynchronize(st), "zc18/final_sync");
    guard.active = false;
    return true;
}

bool cuda_attn_qk_tri_phase1(uint32_t H,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> q_hat,
                             std::span<const int32_t> k_attn,
                             std::span<const ExtField> eq_h,
                             std::span<const ExtField> eq_a,
                             std::span<const ExtField> eq_b,
                             const AttnRoundCommit& commit_round,
                             std::vector<ExtField>& qlo_out,
                             std::vector<ExtField>& qhi_out,
                             std::vector<ExtField>& kcur_out,
                             std::vector<ExtField>& krev_out) {
    return attn_qk_tri_fold(H, T, D, q_hat, k_attn, eq_h, eq_a, eq_b, commit_round,
                           qlo_out, qhi_out, kcur_out, krev_out, nullptr);
}

bool cuda_attn_qk_tri_fold(uint32_t H,
                           uint32_t T,
                           uint32_t D,
                           std::span<const int32_t> q_hat,
                           std::span<const int32_t> k_attn,
                           std::span<const ExtField> eq_h,
                           std::span<const ExtField> eq_a,
                           std::span<const ExtField> eq_b,
                           const AttnRoundCommit& commit_round,
                           std::vector<ExtField>& qlo_out,
                           std::vector<ExtField>& qhi_out,
                           std::vector<ExtField>& kcur_out,
                           std::vector<ExtField>& krev_out,
                           AttnQkTriFoldedAb& ab) {
    return attn_qk_tri_fold(H, T, D, q_hat, k_attn, eq_h, eq_a, eq_b, commit_round,
                           qlo_out, qhi_out, kcur_out, krev_out, &ab);
}

void cuda_sat_round_shift12_witness(std::span<const int64_t> acc_signed,
                                    std::span<Fp> y_lo_out,
                                    std::span<Fp> y_hi_out,
                                    std::span<Fp> r_out,
                                    std::span<Fp> s_out,
                                    std::span<Fp> d0_out,
                                    std::span<Fp> d1_out,
                                    std::span<Fp> d2_out) {
    const size_t n = acc_signed.size();
    if (n == 0ULL) return;
    ARCHZKP_CHECK(y_lo_out.size() == n && y_hi_out.size() == n && r_out.size() == n &&
                  s_out.size() == n && d0_out.size() == n && d1_out.size() == n && d2_out.size() == n);

    const size_t budget = std::max<size_t>(available_vram_budget(), 64ULL * 1024ULL);
    const size_t chunk = std::min<size_t>(n, std::max<size_t>(1024ULL, budget / 64ULL));
    DeviceBuf<int64_t> d_acc(chunk, "srs12/acc");
    DeviceBuf<Fp> d_ylo(chunk, "srs12/ylo");
    DeviceBuf<Fp> d_yhi(chunk, "srs12/yhi");
    DeviceBuf<Fp> d_r(chunk, "srs12/r");
    DeviceBuf<Fp> d_s(chunk, "srs12/s");
    DeviceBuf<Fp> d_d0(chunk, "srs12/d0");
    DeviceBuf<Fp> d_d1(chunk, "srs12/d1");
    DeviceBuf<Fp> d_d2(chunk, "srs12/d2");

    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_acc.get(), acc_signed.data() + off, cnt * sizeof(int64_t),
                              cudaMemcpyHostToDevice), "srs12/H2D acc");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        sat_round_shift12_witness_kernel<<<grid, kBlock>>>(
            d_acc.get(), cnt, nullptr, d_ylo.get(), d_yhi.get(), d_r.get(), d_s.get(),
            d_d0.get(), d_d1.get(), d_d2.get());
        check_cuda(cudaGetLastError(), "srs12/launch");
        check_cuda(cudaMemcpy(y_lo_out.data() + off, d_ylo.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H ylo");
        check_cuda(cudaMemcpy(y_hi_out.data() + off, d_yhi.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H yhi");
        check_cuda(cudaMemcpy(r_out.data() + off, d_r.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H r");
        check_cuda(cudaMemcpy(s_out.data() + off, d_s.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H s");
        check_cuda(cudaMemcpy(d0_out.data() + off, d_d0.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d0");
        check_cuda(cudaMemcpy(d1_out.data() + off, d_d1.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d1");
        check_cuda(cudaMemcpy(d2_out.data() + off, d_d2.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d2");
    }
}

bool cuda_lin_srs12_and_fp_witness(std::span<const int64_t> acc_signed,
                                   std::span<Fp> acc_fp_out,
                                   std::span<Fp> y_lo_out,
                                   std::span<Fp> y_hi_out,
                                   std::span<Fp> r_out,
                                   std::span<Fp> s_out,
                                   std::span<Fp> d0_out,
                                   std::span<Fp> d1_out,
                                   std::span<Fp> d2_out) {
    const size_t n = acc_signed.size();
    if (n == 0ULL) return true;
    ARCHZKP_CHECK(acc_fp_out.size() == n && y_lo_out.size() == n && y_hi_out.size() == n &&
                  r_out.size() == n && s_out.size() == n && d0_out.size() == n &&
                  d1_out.size() == n && d2_out.size() == n);

    const size_t budget = available_vram_budget();
    if (budget < 16ULL * 1024ULL * 1024ULL) return false;
    const size_t chunk = std::min<size_t>(n, budget / 72ULL);
    if (chunk == 0ULL) return false;

    DeviceBuf<int64_t> d_acc(chunk, "lin_srs/acc");
    DeviceBuf<Fp> d_afp(chunk, "lin_srs/afp");
    DeviceBuf<Fp> d_ylo(chunk, "lin_srs/ylo");
    DeviceBuf<Fp> d_yhi(chunk, "lin_srs/yhi");
    DeviceBuf<Fp> d_r(chunk, "lin_srs/r");
    DeviceBuf<Fp> d_s(chunk, "lin_srs/s");
    DeviceBuf<Fp> d_d0(chunk, "lin_srs/d0");
    DeviceBuf<Fp> d_d1(chunk, "lin_srs/d1");
    DeviceBuf<Fp> d_d2(chunk, "lin_srs/d2");

    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_acc.get(), acc_signed.data() + off, cnt * sizeof(int64_t),
                              cudaMemcpyHostToDevice), "lin_srs/H2D acc");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        sat_round_shift12_witness_kernel<<<grid, kBlock>>>(
            d_acc.get(), cnt, d_afp.get(), d_ylo.get(), d_yhi.get(), d_r.get(), d_s.get(),
            d_d0.get(), d_d1.get(), d_d2.get());
        check_cuda(cudaGetLastError(), "lin_srs/launch");
        check_cuda(cudaMemcpy(acc_fp_out.data() + off, d_afp.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H afp");
        check_cuda(cudaMemcpy(y_lo_out.data() + off, d_ylo.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H ylo");
        check_cuda(cudaMemcpy(y_hi_out.data() + off, d_yhi.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H yhi");
        check_cuda(cudaMemcpy(r_out.data() + off, d_r.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H r");
        check_cuda(cudaMemcpy(s_out.data() + off, d_s.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H s");
        check_cuda(cudaMemcpy(d0_out.data() + off, d_d0.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H d0");
        check_cuda(cudaMemcpy(d1_out.data() + off, d_d1.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H d1");
        check_cuda(cudaMemcpy(d2_out.data() + off, d_d2.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "lin_srs/D2H d2");
    }
    return true;
}

bool cuda_clamp_int24_witness(std::span<const int64_t> z_signed,
                              std::span<Fp> y_lo_out,
                              std::span<Fp> y_hi_out,
                              std::span<Fp> s_out,
                              std::span<Fp> d0_out,
                              std::span<Fp> d1_out) {
    const size_t n = z_signed.size();
    if (n == 0ULL) return true;
    ARCHZKP_CHECK(y_lo_out.size() == n && y_hi_out.size() == n && s_out.size() == n &&
                  d0_out.size() == n && d1_out.size() == n);

    const size_t budget = available_vram_budget();
    if (budget < 16ULL * 1024ULL * 1024ULL) return false;
    const size_t chunk = std::min<size_t>(n, budget / 48ULL);
    if (chunk == 0ULL) return false;

    DeviceBuf<int64_t> d_z(chunk, "clp24/z");
    DeviceBuf<Fp> d_ylo(chunk, "clp24/ylo");
    DeviceBuf<Fp> d_yhi(chunk, "clp24/yhi");
    DeviceBuf<Fp> d_s(chunk, "clp24/s");
    DeviceBuf<Fp> d_d0(chunk, "clp24/d0");
    DeviceBuf<Fp> d_d1(chunk, "clp24/d1");

    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_z.get(), z_signed.data() + off, cnt * sizeof(int64_t),
                              cudaMemcpyHostToDevice), "clp24/H2D z");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        clamp_int24_witness_kernel<<<grid, kBlock>>>(
            d_z.get(), cnt, d_ylo.get(), d_yhi.get(), d_s.get(), d_d0.get(), d_d1.get());
        check_cuda(cudaGetLastError(), "clp24/launch");
        check_cuda(cudaMemcpy(y_lo_out.data() + off, d_ylo.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "clp24/D2H ylo");
        check_cuda(cudaMemcpy(y_hi_out.data() + off, d_yhi.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "clp24/D2H yhi");
        check_cuda(cudaMemcpy(s_out.data() + off, d_s.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "clp24/D2H s");
        check_cuda(cudaMemcpy(d0_out.data() + off, d_d0.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "clp24/D2H d0");
        check_cuda(cudaMemcpy(d1_out.data() + off, d_d1.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "clp24/D2H d1");
    }
    return true;
}

template <typename SrcT, typename KernelFn>
static bool run_convert_to_fp(std::span<const SrcT> src, std::span<Fp> dst, KernelFn kernel_fn) {
    const size_t n = src.size();
    if (n == 0ULL) return true;
    ARCHZKP_CHECK(dst.size() == n);
    const size_t budget = available_vram_budget();
    if (budget < 16ULL * 1024ULL * 1024ULL) return false;
    const size_t chunk = std::min<size_t>(n, budget / (sizeof(SrcT) + sizeof(Fp)));
    if (chunk == 0ULL) return false;

    DeviceBuf<SrcT> d_src(chunk, "conv_fp/src");
    DeviceBuf<Fp> d_dst(chunk, "conv_fp/dst");
    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_src.get(), src.data() + off, cnt * sizeof(SrcT),
                              cudaMemcpyHostToDevice), "conv_fp/H2D");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        kernel_fn<<<grid, kBlock>>>(d_src.get(), cnt, d_dst.get());
        check_cuda(cudaGetLastError(), "conv_fp/launch");
        check_cuda(cudaMemcpy(dst.data() + off, d_dst.get(), cnt * sizeof(Fp),
                              cudaMemcpyDeviceToHost), "conv_fp/D2H");
    }
    return true;
}

bool cuda_convert_i32_to_fp(std::span<const int32_t> src, std::span<Fp> dst) {
    return run_convert_to_fp<int32_t>(src, dst, convert_i32_to_fp_kernel);
}
bool cuda_convert_i64_to_fp(std::span<const int64_t> src, std::span<Fp> dst) {
    return run_convert_to_fp<int64_t>(src, dst, convert_i64_to_fp_kernel);
}
bool cuda_convert_u32_to_fp(std::span<const uint32_t> src, std::span<Fp> dst) {
    return run_convert_to_fp<uint32_t>(src, dst, convert_u32_to_fp_kernel);
}
bool cuda_convert_u64_to_fp(std::span<const uint64_t> src, std::span<Fp> dst) {
    return run_convert_to_fp<uint64_t>(src, dst, convert_u64_to_fp_kernel);
}

bool cuda_norm_slot3_witness(uint32_t B_norm,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> u_eff,
                             std::span<const uint64_t> r_slot,
                             std::span<const int32_t> n_mid,
                             std::span<const int32_t> gamma,
                             const NormSlot3OutSpans& out) {
    if (B_norm == 0U || T == 0U || D == 0U) return true;
    const size_t td = static_cast<size_t>(T) * D;
    const size_t total = static_cast<size_t>(B_norm) * td;
    ARCHZKP_CHECK(u_eff.size() == total && n_mid.size() == total &&
                  r_slot.size() == static_cast<size_t>(B_norm) * T &&
                  gamma.size() == static_cast<size_t>(B_norm) * D);

    const size_t per_u_bytes = td * (2ULL * sizeof(int32_t) + 13ULL * sizeof(Fp)) +
                               static_cast<size_t>(T) * sizeof(uint64_t) +
                               static_cast<size_t>(D) * sizeof(int32_t);
    const size_t budget = available_vram_budget();
    if (budget < per_u_bytes + 1024ULL) return false;
    const uint32_t u_alloc = std::min<uint32_t>(B_norm, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_u_bytes)));
    const size_t n_alloc = static_cast<size_t>(u_alloc) * td;

    DeviceBuf<int32_t> d_ueff(n_alloc, "norm3/ueff");
    DeviceBuf<uint64_t> d_rsl(static_cast<size_t>(u_alloc) * T, "norm3/rsl");
    DeviceBuf<int32_t> d_nmid(n_alloc, "norm3/nmid");
    DeviceBuf<int32_t> d_gam(static_cast<size_t>(u_alloc) * D, "norm3/gam");
    DeviceBuf<Fp> d_nm_ylo(n_alloc, "norm3/o0"), d_nm_yhi(n_alloc, "norm3/o1"), d_nm_r(n_alloc, "norm3/o2"),
                  d_nm_s(n_alloc, "norm3/o3"), d_nm_d0(n_alloc, "norm3/o4"), d_nm_d1(n_alloc, "norm3/o5"),
                  d_nm_d2(n_alloc, "norm3/o6");
    DeviceBuf<Fp> d_yn_ylo(n_alloc, "norm3/o7"), d_yn_yhi(n_alloc, "norm3/o8"), d_yn_r(n_alloc, "norm3/o9"),
                  d_yn_s(n_alloc, "norm3/o10"), d_yn_d0(n_alloc, "norm3/o11"), d_yn_d1(n_alloc, "norm3/o12");
    DeviceBuf<uint32_t> d_err(1, "norm3/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "norm3/zero err");

    const NormSlot3DevOut dout{
        d_nm_ylo.get(), d_nm_yhi.get(), d_nm_r.get(), d_nm_s.get(), d_nm_d0.get(), d_nm_d1.get(), d_nm_d2.get(),
        d_yn_ylo.get(), d_yn_yhi.get(), d_yn_r.get(), d_yn_s.get(), d_yn_d0.get(), d_yn_d1.get(),
    };
    const uint32_t log2_D = host_log2_pow2(D);
    const uint32_t log2_T = host_log2_pow2(T);
    constexpr unsigned kBlock = 256U;

    for (uint32_t u0 = 0U; u0 < B_norm; u0 += u_alloc) {
        const uint32_t u_cnt = std::min<uint32_t>(u_alloc, B_norm - u0);
        const size_t off = static_cast<size_t>(u0) * td;
        const size_t cnt = static_cast<size_t>(u_cnt) * td;
        check_cuda(cudaMemcpy(d_ueff.get(), u_eff.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "norm3/H2D ueff");
        check_cuda(cudaMemcpy(d_rsl.get(), r_slot.data() + static_cast<size_t>(u0) * T,
                              static_cast<size_t>(u_cnt) * T * sizeof(uint64_t), cudaMemcpyHostToDevice), "norm3/H2D rsl");
        check_cuda(cudaMemcpy(d_nmid.get(), n_mid.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "norm3/H2D nmid");
        check_cuda(cudaMemcpy(d_gam.get(), gamma.data() + static_cast<size_t>(u0) * D,
                              static_cast<size_t>(u_cnt) * D * sizeof(int32_t), cudaMemcpyHostToDevice), "norm3/H2D gam");

        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        norm_slot3_witness_kernel<<<grid, kBlock>>>(
            cnt, log2_D, log2_T, d_ueff.get(), d_rsl.get(), d_nmid.get(), d_gam.get(), dout, d_err.get());
        check_cuda(cudaGetLastError(), "norm3/launch");

        const size_t bytes = cnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.nm_ylo.data() + off, d_nm_ylo.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_yhi.data() + off, d_nm_yhi.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_r.data() + off, d_nm_r.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_s.data() + off, d_nm_s.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_d0.data() + off, d_nm_d0.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_d1.data() + off, d_nm_d1.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.nm_d2.data() + off, d_nm_d2.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_ylo.data() + off, d_yn_ylo.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_yhi.data() + off, d_yn_yhi.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_r.data() + off, d_yn_r.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_s.data() + off, d_yn_s.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_d0.data() + off, d_yn_d0.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
        check_cuda(cudaMemcpy(out.yn_d1.data() + off, d_yn_d1.get(), bytes, cudaMemcpyDeviceToHost), "norm3/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "norm3/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_rope_y_split_witness(std::span<const int32_t> y_rope,
                               std::span<Fp> yr_lo,
                               std::span<Fp> yr_hi) {
    const size_t n = y_rope.size();
    if (n == 0ULL) return true;
    ARCHZKP_CHECK(yr_lo.size() == n && yr_hi.size() == n);
    const size_t budget = available_vram_budget();
    if (budget < 16ULL * 1024ULL * 1024ULL) return false;
    const size_t chunk = std::min<size_t>(n, budget / 20ULL);
    if (chunk == 0ULL) return false;

    DeviceBuf<int32_t> d_in(chunk, "rope_y/in");
    DeviceBuf<Fp> d_lo(chunk, "rope_y/lo");
    DeviceBuf<Fp> d_hi(chunk, "rope_y/hi");
    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_in.get(), y_rope.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope_y/H2D");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        rope_y_split_witness_kernel<<<grid, kBlock>>>(d_in.get(), cnt, d_lo.get(), d_hi.get());
        check_cuda(cudaGetLastError(), "rope_y/launch");
        check_cuda(cudaMemcpy(yr_lo.data() + off, d_lo.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "rope_y/D2H lo");
        check_cuda(cudaMemcpy(yr_hi.data() + off, d_hi.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "rope_y/D2H hi");
    }
    return true;
}

bool cuda_rope_half_witness(uint32_t B_rope,
                            uint32_t T,
                            uint32_t D,
                            std::span<const int32_t> u_rope,
                            std::span<const uint32_t> rope_amp,
                            std::span<const uint32_t> q_rot,
                            std::span<const uint32_t> phi_rot,
                            std::span<const uint32_t> lo_rot,
                            std::span<const int32_t> c_raw,
                            std::span<const int32_t> s_raw,
                            std::span<const int32_t> c_rot,
                            std::span<const int32_t> s_rot,
                            const RopeHalfOutSpans& out) {
    if (B_rope == 0U || T == 0U || D == 0U) return true;
    const uint32_t Dh = D / 2U;
    const size_t tdh = static_cast<size_t>(T) * Dh;
    const size_t per_u_bytes = tdh * (9ULL * sizeof(uint32_t) + 22ULL * sizeof(Fp)) + sizeof(uint32_t);
    const size_t budget = available_vram_budget();
    if (budget < per_u_bytes + 1024ULL) return false;
    const uint32_t u_alloc = std::min<uint32_t>(B_rope, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_u_bytes)));
    const size_t nh_alloc = static_cast<size_t>(u_alloc) * tdh;

    DeviceBuf<int32_t> d_urope(2ULL * nh_alloc, "rope/u");
    DeviceBuf<uint32_t> d_amp(u_alloc, "rope/amp"), d_qrot(nh_alloc, "rope/qr"),
                        d_phi(nh_alloc, "rope/phi"), d_lo(nh_alloc, "rope/lo");
    DeviceBuf<int32_t> d_craw(nh_alloc, "rope/cr"), d_sraw(nh_alloc, "rope/sr"),
                       d_crot(nh_alloc, "rope/crt"), d_srot(nh_alloc, "rope/srt");
    DeviceBuf<Fp> d_o0(nh_alloc, "rope/o"), d_o1(nh_alloc, "rope/o"), d_o2(nh_alloc, "rope/o"),
                  d_o3(nh_alloc, "rope/o"), d_o4(nh_alloc, "rope/o"), d_o5(nh_alloc, "rope/o"),
                  d_o6(nh_alloc, "rope/o"), d_o7(nh_alloc, "rope/o"), d_o8(nh_alloc, "rope/o"),
                  d_o9(nh_alloc, "rope/o"), d_o10(nh_alloc, "rope/o"), d_o11(nh_alloc, "rope/o"),
                  d_o12(nh_alloc, "rope/o"), d_o13(nh_alloc, "rope/o"), d_o14(nh_alloc, "rope/o"),
                  d_o15(nh_alloc, "rope/o"), d_o16(nh_alloc, "rope/o"), d_o17(nh_alloc, "rope/o"),
                  d_o18(out.cos_idx.empty() ? 0ULL : nh_alloc, "rope/o"),
                  d_o19(out.cos_val.empty() ? 0ULL : nh_alloc, "rope/o"),
                  d_o20(out.sin_idx.empty() ? 0ULL : nh_alloc, "rope/o"),
                  d_o21(out.sin_val.empty() ? 0ULL : nh_alloc, "rope/o");
    DeviceBuf<uint32_t> d_err(1, "rope/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "rope/zero err");

    const RopeHalfDevIn din{
        d_urope.get(), d_amp.get(), d_qrot.get(), d_phi.get(), d_lo.get(),
        d_craw.get(), d_sraw.get(), d_crot.get(), d_srot.get(),
    };
    const RopeHalfDevOut dout{
        d_o0.get(), d_o1.get(), d_o2.get(), d_o3.get(),
        d_o4.get(), d_o5.get(), d_o6.get(), d_o7.get(),
        d_o8.get(), d_o9.get(),
        d_o10.get(), d_o11.get(), d_o12.get(), d_o13.get(),
        d_o14.get(), d_o15.get(), d_o16.get(), d_o17.get(),
        d_o18.get(), d_o19.get(), d_o20.get(), d_o21.get(),
    };
    const uint32_t log2_TDh = host_log2_pow2(T) + host_log2_pow2(Dh);
    constexpr unsigned kBlock = 256U;

    for (uint32_t u0 = 0U; u0 < B_rope; u0 += u_alloc) {
        const uint32_t u_cnt = std::min<uint32_t>(u_alloc, B_rope - u0);
        const size_t off = static_cast<size_t>(u0) * tdh;
        const size_t cnt = static_cast<size_t>(u_cnt) * tdh;
        check_cuda(cudaMemcpy(d_urope.get(), u_rope.data() + 2ULL * off, 2ULL * cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_amp.get(), rope_amp.data() + u0, static_cast<size_t>(u_cnt) * sizeof(uint32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_qrot.get(), q_rot.data() + off, cnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_phi.get(), phi_rot.data() + off, cnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_lo.get(), lo_rot.data() + off, cnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_craw.get(), c_raw.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_sraw.get(), s_raw.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_crot.get(), c_rot.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope/H2D");
        check_cuda(cudaMemcpy(d_srot.get(), s_rot.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "rope/H2D");

        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        rope_half_witness_kernel<<<grid, kBlock>>>(cnt, log2_TDh, din, dout, d_err.get());
        check_cuda(cudaGetLastError(), "rope/launch");

        const size_t bytes = cnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.qrot_lo.data() + off, d_o0.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.qrot_hi.data() + off, d_o1.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.phi.data() + off, d_o2.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.lo.data() + off, d_o3.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.cr_lo.data() + off, d_o4.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.cr_hi.data() + off, d_o5.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.sr_lo.data() + off, d_o6.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.sr_hi.data() + off, d_o7.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.r_crot.data() + off, d_o8.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.r_srot.data() + off, d_o9.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.ye_s.data() + off, d_o10.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.ye_d0.data() + off, d_o11.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.ye_d1.data() + off, d_o12.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.r_ye.data() + off, d_o13.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.yo_s.data() + off, d_o14.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.yo_d0.data() + off, d_o15.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.yo_d1.data() + off, d_o16.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        check_cuda(cudaMemcpy(out.r_yo.data() + off, d_o17.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        if (!out.cos_idx.empty()) check_cuda(cudaMemcpy(out.cos_idx.data() + off, d_o18.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        if (!out.cos_val.empty()) check_cuda(cudaMemcpy(out.cos_val.data() + off, d_o19.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        if (!out.sin_idx.empty()) check_cuda(cudaMemcpy(out.sin_idx.data() + off, d_o20.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
        if (!out.sin_val.empty()) check_cuda(cudaMemcpy(out.sin_val.data() + off, d_o21.get(), bytes, cudaMemcpyDeviceToHost), "rope/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "rope/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_swiglu_witness(std::span<const int32_t> u_gate,
                         std::span<const int32_t> v_up,
                         std::span<const int32_t> s_silu,
                         std::span<const int32_t> t_fn_silu,
                         const SwigluOutSpans& out) {
    const size_t n = u_gate.size();
    if (n == 0ULL) return true;
    ARCHZKP_CHECK(v_up.size() == n && s_silu.size() == n && t_fn_silu.size() >= T_FN_SILU_SIZE);

    const size_t budget = available_vram_budget();
    if (budget < 16ULL * 1024ULL * 1024ULL) return false;
    const size_t per_elem = 3ULL * sizeof(int32_t) + 17ULL * sizeof(Fp);  // 148 B
    const size_t chunk = std::min<size_t>(n, (budget - T_FN_SILU_SIZE * sizeof(int32_t)) / per_elem);
    if (chunk == 0ULL) return false;

    const bool need_fval = !out.f_val.empty();
    DeviceBuf<int32_t> d_lut(need_fval ? T_FN_SILU_SIZE : 0ULL, "swi/lut");
    if (need_fval) {
        check_cuda(cudaMemcpy(d_lut.get(), t_fn_silu.data(),
                              static_cast<size_t>(T_FN_SILU_SIZE) * sizeof(int32_t), cudaMemcpyHostToDevice),
                   "swi/H2D lut");
    }

    DeviceBuf<int32_t> d_ug(chunk, "swi/ug"), d_vu(chunk, "swi/vu"), d_ss(chunk, "swi/ss");
    DeviceBuf<Fp> d_o0(chunk, "swi/o"), d_o1(chunk, "swi/o"), d_o2(chunk, "swi/o"), d_o3(chunk, "swi/o"),
                  d_o4(chunk, "swi/o"), d_o5(chunk, "swi/o"), d_o6(chunk, "swi/o"), d_o7(chunk, "swi/o"),
                  d_o8(out.f_idx.empty() ? 0ULL : chunk, "swi/o"),
                  d_o9(need_fval ? chunk : 0ULL, "swi/o"),
                  d_o10(chunk, "swi/o"), d_o11(chunk, "swi/o"),
                  d_o12(chunk, "swi/o"), d_o13(chunk, "swi/o"), d_o14(chunk, "swi/o"), d_o15(chunk, "swi/o"),
                  d_o16(chunk, "swi/o");
    DeviceBuf<uint32_t> d_err(1, "swi/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "swi/zero err");

    const SwigluDevOut dout{
        d_o0.get(), d_o1.get(), d_o2.get(), d_o3.get(), d_o4.get(), d_o5.get(), d_o6.get(), d_o7.get(),
        d_o8.get(), d_o9.get(), d_o10.get(), d_o11.get(), d_o12.get(), d_o13.get(), d_o14.get(),
        d_o15.get(), d_o16.get(),
    };
    constexpr unsigned kBlock = 256U;

    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_ug.get(), u_gate.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "swi/H2D");
        check_cuda(cudaMemcpy(d_vu.get(), v_up.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "swi/H2D");
        check_cuda(cudaMemcpy(d_ss.get(), s_silu.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "swi/H2D");

        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        swiglu_witness_kernel<<<grid, kBlock>>>(cnt, d_ug.get(), d_vu.get(), d_ss.get(), d_lut.get(), dout, d_err.get());
        check_cuda(cudaGetLastError(), "swi/launch");

        const size_t bytes = cnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.u_gate_fp.data() + off, d_o0.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.v_up_fp.data() + off, d_o1.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.x_lo.data() + off, d_o2.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.x_hi.data() + off, d_o3.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.s_neg.data() + off, d_o4.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.s_pos.data() + off, d_o5.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.sd0.data() + off, d_o6.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.sd1.data() + off, d_o7.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        if (!out.f_idx.empty()) check_cuda(cudaMemcpy(out.f_idx.data() + off, d_o8.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        if (!out.f_val.empty()) check_cuda(cudaMemcpy(out.f_val.data() + off, d_o9.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.y_lo.data() + off, d_o10.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.y_hi.data() + off, d_o11.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.r_p.data() + off, d_o12.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.y_s.data() + off, d_o13.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.d0.data() + off, d_o14.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.d1.data() + off, d_o15.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
        check_cuda(cudaMemcpy(out.d2.data() + off, d_o16.get(), bytes, cudaMemcpyDeviceToHost), "swi/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "swi/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_attn_feat3_witness(uint32_t B_attn,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> q_attn,
                             std::span<const uint32_t> q_scale,
                             std::span<const int32_t> o_attn,
                             std::span<const uint64_t> rem_attn,
                             std::span<const int64_t> z_attn,
                             const AttnFeat3OutSpans& out) {
    if (B_attn == 0U || T == 0U || D == 0U) return true;
    const size_t td = static_cast<size_t>(T) * D;
    const size_t per_h_bytes = td * (2ULL * sizeof(int32_t) + sizeof(uint64_t) + 14ULL * sizeof(Fp)) +
                               static_cast<size_t>(T) * sizeof(int64_t) + sizeof(uint32_t);
    const size_t budget = available_vram_budget();
    if (budget < per_h_bytes + 1024ULL) return false;
    const uint32_t h_alloc = std::min<uint32_t>(B_attn, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_h_bytes)));
    const size_t n_alloc = static_cast<size_t>(h_alloc) * td;

    DeviceBuf<int32_t> d_q(n_alloc, "af3/q"), d_o(n_alloc, "af3/o");
    DeviceBuf<uint32_t> d_qsc(h_alloc, "af3/qsc");
    DeviceBuf<uint64_t> d_rem(n_alloc, "af3/rem");
    DeviceBuf<int64_t> d_z(static_cast<size_t>(h_alloc) * T, "af3/z");
    DeviceBuf<Fp> d_o0(n_alloc, "af3/o"), d_o1(n_alloc, "af3/o"), d_o2(n_alloc, "af3/o"),
                  d_o3(n_alloc, "af3/o"), d_o4(n_alloc, "af3/o"), d_o5(n_alloc, "af3/o"),
                  d_o6(n_alloc, "af3/o"), d_o7(n_alloc, "af3/o"), d_o8(n_alloc, "af3/o"),
                  d_o9(n_alloc, "af3/o"), d_o10(n_alloc, "af3/o"), d_o11(n_alloc, "af3/o"),
                  d_o12(n_alloc, "af3/o"), d_o13(n_alloc, "af3/o");
    DeviceBuf<uint32_t> d_err(1, "af3/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "af3/zero err");

    const AttnFeat3DevOut dout{
        d_o0.get(), d_o1.get(), d_o2.get(), d_o3.get(), d_o4.get(), d_o5.get(),
        d_o6.get(), d_o7.get(),
        d_o8.get(), d_o9.get(), d_o10.get(), d_o11.get(), d_o12.get(), d_o13.get(),
    };
    const uint32_t log2_D = host_log2_pow2(D);
    const uint32_t log2_T = host_log2_pow2(T);
    constexpr unsigned kBlock = 256U;

    for (uint32_t h0 = 0U; h0 < B_attn; h0 += h_alloc) {
        const uint32_t h_cnt = std::min<uint32_t>(h_alloc, B_attn - h0);
        const size_t off = static_cast<size_t>(h0) * td;
        const size_t cnt = static_cast<size_t>(h_cnt) * td;
        check_cuda(cudaMemcpy(d_q.get(), q_attn.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "af3/H2D");
        check_cuda(cudaMemcpy(d_qsc.get(), q_scale.data() + h0, static_cast<size_t>(h_cnt) * sizeof(uint32_t), cudaMemcpyHostToDevice), "af3/H2D");
        check_cuda(cudaMemcpy(d_o.get(), o_attn.data() + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice), "af3/H2D");
        check_cuda(cudaMemcpy(d_rem.get(), rem_attn.data() + off, cnt * sizeof(uint64_t), cudaMemcpyHostToDevice), "af3/H2D");
        check_cuda(cudaMemcpy(d_z.get(), z_attn.data() + static_cast<size_t>(h0) * T,
                              static_cast<size_t>(h_cnt) * T * sizeof(int64_t), cudaMemcpyHostToDevice), "af3/H2D");

        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        attn_feat3_witness_kernel<<<grid, kBlock>>>(
            cnt, log2_D, log2_T, d_q.get(), d_qsc.get(), d_o.get(), d_rem.get(), d_z.get(), dout, d_err.get());
        check_cuda(cudaGetLastError(), "af3/launch");

        const size_t bytes = cnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.qh_ylo.data() + off, d_o0.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.qh_yhi.data() + off, d_o1.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.qh_r.data() + off, d_o2.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.qh_s.data() + off, d_o3.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.qh_d0.data() + off, d_o4.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.qh_d1.data() + off, d_o5.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.oa_ylo.data() + off, d_o6.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.oa_yhi.data() + off, d_o7.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.ra0.data() + off, d_o8.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.ra1.data() + off, d_o9.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.ra2.data() + off, d_o10.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.rg0.data() + off, d_o11.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.rg1.data() + off, d_o12.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
        check_cuda(cudaMemcpy(out.rg2.data() + off, d_o13.get(), bytes, cudaMemcpyDeviceToHost), "af3/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "af3/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_attn_tri_fold_witness(uint32_t B_attn,
                                uint32_t T,
                                const AttnTriInSpans& in,
                                const AttnTriOutSpans& out) {
    if (B_attn == 0U || T < 2U) return true;
    const uint32_t Th = T / 2U;
    const size_t tt = static_cast<size_t>(T) * T;
    const size_t tht = static_cast<size_t>(Th) * T;
    const size_t per_h_bytes = tt * (7ULL * sizeof(uint32_t) + 4ULL * sizeof(int64_t)) +
                               tht * (19ULL * sizeof(Fp));
    const size_t budget = available_vram_budget();
    if (budget < per_h_bytes + 1024ULL) return false;
    const uint32_t h_alloc = std::min<uint32_t>(B_attn, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_h_bytes)));
    const size_t in_alloc = static_cast<size_t>(h_alloc) * tt;
    const size_t out_alloc = static_cast<size_t>(h_alloc) * tht;

    const bool need_rexp = !out.exp_val.empty();
    DeviceBuf<uint32_t> d_mwin(in_alloc, "atri/i"), d_din(in_alloc, "atri/i"), d_dout(in_alloc, "atri/i"),
                        d_bbig(in_alloc, "atri/i"), d_uidx(in_alloc, "atri/i"),
                        d_rexp(need_rexp ? in_alloc : 0ULL, "atri/i"),
                        d_ea(in_alloc, "atri/i");
    DeviceBuf<int64_t> d_sqk(in_alloc, "atri/i"), d_udiff(in_alloc, "atri/i"),
                       d_rqk(in_alloc, "atri/i"), d_dbig(in_alloc, "atri/i");
    DeviceBuf<Fp> d_o0(out_alloc, "atri/o"), d_o1(out_alloc, "atri/o"), d_o2(out_alloc, "atri/o"),
                  d_o3(out_alloc, "atri/o"), d_o4(out_alloc, "atri/o"), d_o5(out_alloc, "atri/o"),
                  d_o6(out_alloc, "atri/o"), d_o7(out_alloc, "atri/o"), d_o8(out_alloc, "atri/o"),
                  d_o9(out_alloc, "atri/o"), d_o10(out_alloc, "atri/o"), d_o11(out_alloc, "atri/o"),
                  d_o12(out_alloc, "atri/o"), d_o13(out_alloc, "atri/o"),
                  d_o14(out.exp_idx.empty() ? 0ULL : out_alloc, "atri/o"),
                  d_o15(need_rexp ? out_alloc : 0ULL, "atri/o"),
                  d_o16(out_alloc, "atri/o"), d_o17(out_alloc, "atri/o"),
                  d_o18(out_alloc, "atri/o");
    DeviceBuf<uint32_t> d_err(1, "atri/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "atri/zero err");

    const AttnTriDevIn din{
        d_mwin.get(), d_din.get(), d_dout.get(), d_bbig.get(), d_uidx.get(), d_rexp.get(), d_ea.get(),
        d_sqk.get(), d_udiff.get(), d_rqk.get(), d_dbig.get(),
    };
    const AttnTriDevOut dout{
        d_o0.get(), d_o1.get(), d_o2.get(), d_o3.get(), d_o4.get(),
        d_o5.get(), d_o6.get(), d_o7.get(), d_o8.get(),
        d_o9.get(), d_o10.get(), d_o11.get(), d_o12.get(),
        d_o13.get(), d_o14.get(), d_o15.get(),
        d_o16.get(), d_o17.get(), d_o18.get(),
    };
    const uint32_t log2_T = host_log2_pow2(T);
    const uint32_t log2_Th = host_log2_pow2(Th);
    constexpr unsigned kBlock = 256U;

    for (uint32_t h0 = 0U; h0 < B_attn; h0 += h_alloc) {
        const uint32_t h_cnt = std::min<uint32_t>(h_alloc, B_attn - h0);
        const size_t ioff = static_cast<size_t>(h0) * tt;
        const size_t icnt = static_cast<size_t>(h_cnt) * tt;
        const size_t ooff = static_cast<size_t>(h0) * tht;
        const size_t ocnt = static_cast<size_t>(h_cnt) * tht;

        check_cuda(cudaMemcpy(d_mwin.get(), in.m_win.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_din.get(), in.d_in.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_dout.get(), in.d_out.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_bbig.get(), in.b_big.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_uidx.get(), in.u_idx.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        if (need_rexp) {
            check_cuda(cudaMemcpy(d_rexp.get(), in.raw_exp.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        }
        check_cuda(cudaMemcpy(d_ea.get(), in.e_attn.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_sqk.get(), in.s_qk.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_udiff.get(), in.u_diff.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_rqk.get(), in.r_qk.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "atri/H2D");
        check_cuda(cudaMemcpy(d_dbig.get(), in.d_big.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "atri/H2D");

        const unsigned grid = static_cast<unsigned>((ocnt + kBlock - 1ULL) / kBlock);
        attn_tri_fold_witness_kernel<<<grid, kBlock>>>(ocnt, T, log2_T, log2_Th, din, dout, d_err.get());
        check_cuda(cudaGetLastError(), "atri/launch");

        const size_t bytes = ocnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.m_win.data() + ooff, d_o0.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.s_qk.data() + ooff, d_o1.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.u_diff.data() + ooff, d_o2.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.b_big.data() + ooff, d_o3.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.e_tri.data() + ooff, d_o4.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.din0.data() + ooff, d_o5.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.din1.data() + ooff, d_o6.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.dout0.data() + ooff, d_o7.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.dout1.data() + ooff, d_o8.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.sqk0.data() + ooff, d_o9.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.sqk1.data() + ooff, d_o10.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.sqk2.data() + ooff, d_o11.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.r_qk.data() + ooff, d_o12.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.u_idx.data() + ooff, d_o13.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        if (!out.exp_idx.empty()) check_cuda(cudaMemcpy(out.exp_idx.data() + ooff, d_o14.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        if (need_rexp) check_cuda(cudaMemcpy(out.exp_val.data() + ooff, d_o15.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.db0.data() + ooff, d_o16.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.db1.data() + ooff, d_o17.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
        check_cuda(cudaMemcpy(out.db2.data() + ooff, d_o18.get(), bytes, cudaMemcpyDeviceToHost), "atri/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "atri/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_attn_diag_witness(uint32_t B_attn,
                            uint32_t T,
                            std::span<const int64_t> s_qk,
                            std::span<const uint32_t> b_big,
                            std::span<const uint32_t> e_attn,
                            std::span<const int64_t> r_qk,
                            std::span<const uint32_t> u_idx,
                            std::span<const uint32_t> raw_exp,
                            std::span<const int64_t> d_big,
                            const AttnDiagOutSpans& out) {
    if (B_attn == 0U || T < 2U) return true;
    const uint32_t Th = T / 2U;
    const size_t tt = static_cast<size_t>(T) * T;
    const size_t per_h_bytes = tt * (4ULL * sizeof(uint32_t) + 3ULL * sizeof(int64_t)) +
                               static_cast<size_t>(Th) * (13ULL * sizeof(Fp));
    const size_t budget = available_vram_budget();
    if (budget < per_h_bytes + 1024ULL) return false;
    const uint32_t h_alloc = std::min<uint32_t>(B_attn, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_h_bytes)));
    const size_t in_alloc = static_cast<size_t>(h_alloc) * tt;
    const size_t out_alloc = static_cast<size_t>(h_alloc) * Th;

    const bool need_rexp = !out.expd_val.empty();
    DeviceBuf<int64_t> d_sqk(in_alloc, "adiag/i"), d_rqk(in_alloc, "adiag/i"), d_dbig(in_alloc, "adiag/i");
    DeviceBuf<uint32_t> d_bbig(in_alloc, "adiag/i"), d_ea(in_alloc, "adiag/i"),
                        d_uidx(in_alloc, "adiag/i"), d_rexp(need_rexp ? in_alloc : 0ULL, "adiag/i");
    DeviceBuf<Fp> d_o0(out_alloc, "adiag/o"), d_o1(out_alloc, "adiag/o"), d_o2(out_alloc, "adiag/o"),
                  d_o3(out_alloc, "adiag/o"), d_o4(out_alloc, "adiag/o"), d_o5(out_alloc, "adiag/o"),
                  d_o6(out_alloc, "adiag/o"), d_o7(out_alloc, "adiag/o"),
                  d_o8(out.expd_idx.empty() ? 0ULL : out_alloc, "adiag/o"),
                  d_o9(need_rexp ? out_alloc : 0ULL, "adiag/o"),
                  d_o10(out_alloc, "adiag/o"), d_o11(out_alloc, "adiag/o"),
                  d_o12(out_alloc, "adiag/o");
    DeviceBuf<uint32_t> d_err(1, "adiag/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "adiag/zero err");

    const AttnDiagDevOut dout{
        d_o0.get(), d_o1.get(), d_o2.get(), d_o3.get(), d_o4.get(), d_o5.get(), d_o6.get(),
        d_o7.get(), d_o8.get(), d_o9.get(), d_o10.get(), d_o11.get(), d_o12.get(),
    };
    const uint32_t log2_T = host_log2_pow2(T);
    const uint32_t log2_Th = host_log2_pow2(Th);
    constexpr unsigned kBlock = 256U;

    for (uint32_t h0 = 0U; h0 < B_attn; h0 += h_alloc) {
        const uint32_t h_cnt = std::min<uint32_t>(h_alloc, B_attn - h0);
        const size_t ioff = static_cast<size_t>(h0) * tt;
        const size_t icnt = static_cast<size_t>(h_cnt) * tt;
        const size_t ooff = static_cast<size_t>(h0) * Th;
        const size_t ocnt = static_cast<size_t>(h_cnt) * Th;

        check_cuda(cudaMemcpy(d_sqk.get(), s_qk.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "adiag/H2D");
        check_cuda(cudaMemcpy(d_bbig.get(), b_big.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "adiag/H2D");
        check_cuda(cudaMemcpy(d_ea.get(), e_attn.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "adiag/H2D");
        check_cuda(cudaMemcpy(d_rqk.get(), r_qk.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "adiag/H2D");
        check_cuda(cudaMemcpy(d_uidx.get(), u_idx.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "adiag/H2D");
        if (need_rexp) {
            check_cuda(cudaMemcpy(d_rexp.get(), raw_exp.data() + ioff, icnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "adiag/H2D");
        }
        check_cuda(cudaMemcpy(d_dbig.get(), d_big.data() + ioff, icnt * sizeof(int64_t), cudaMemcpyHostToDevice), "adiag/H2D");

        const unsigned grid = static_cast<unsigned>((ocnt + kBlock - 1ULL) / kBlock);
        attn_diag_witness_kernel<<<grid, kBlock>>>(
            ocnt, Th, log2_T, log2_Th, d_sqk.get(), d_bbig.get(), d_ea.get(), d_rqk.get(),
            d_uidx.get(), d_rexp.get(), d_dbig.get(), dout, d_err.get());
        check_cuda(cudaGetLastError(), "adiag/launch");

        const size_t bytes = ocnt * sizeof(Fp);
        check_cuda(cudaMemcpy(out.sqk_d.data() + ooff, d_o0.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.bbig_d.data() + ooff, d_o1.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.e_diag.data() + ooff, d_o2.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.sqkd0.data() + ooff, d_o3.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.sqkd1.data() + ooff, d_o4.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.sqkd2.data() + ooff, d_o5.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.r_qkd.data() + ooff, d_o6.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.uidx_d.data() + ooff, d_o7.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        if (!out.expd_idx.empty()) check_cuda(cudaMemcpy(out.expd_idx.data() + ooff, d_o8.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        if (need_rexp) check_cuda(cudaMemcpy(out.expd_val.data() + ooff, d_o9.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.dbd0.data() + ooff, d_o10.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.dbd1.data() + ooff, d_o11.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
        check_cuda(cudaMemcpy(out.dbd2.data() + ooff, d_o12.get(), bytes, cudaMemcpyDeviceToHost), "adiag/D2H");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "adiag/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

bool cuda_attn_peak_route_witness(uint32_t B_attn,
                                  uint32_t T,
                                  std::span<const uint32_t> j_peak,
                                  std::span<Fp> bpk_tri,
                                  std::span<Fp> apk,
                                  std::span<Fp> bpk,
                                  std::span<Fp> dpk0,
                                  std::span<Fp> dpk1,
                                  std::span<Fp> m_attn_peak) {
    if (B_attn == 0U || T < 2U) return true;
    static_assert(sizeof(Fp) == sizeof(unsigned long long), "Fp must match unsigned long long");
    const uint32_t Th = T / 2U;
    const size_t tht = static_cast<size_t>(Th) * T;
    const size_t per_h_bytes = static_cast<size_t>(T) * (sizeof(uint32_t) + 5ULL * sizeof(Fp)) +
                               tht * sizeof(unsigned long long);
    const size_t budget = available_vram_budget();
    if (budget < per_h_bytes + 1024ULL) return false;
    const uint32_t h_alloc = std::min<uint32_t>(B_attn, std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_h_bytes)));
    const size_t r_alloc = static_cast<size_t>(h_alloc) * T;
    const size_t m_alloc = static_cast<size_t>(h_alloc) * tht;

    DeviceBuf<uint32_t> d_jp(r_alloc, "apk/jp");
    DeviceBuf<Fp> d_btri(r_alloc, "apk/btri"), d_apk(r_alloc, "apk/apk"), d_bpk(r_alloc, "apk/bpk"),
                  d_dpk0(r_alloc, "apk/d0"), d_dpk1(r_alloc, "apk/d1");
    DeviceBuf<unsigned long long> d_mpk(m_alloc, "apk/mpk");
    DeviceBuf<uint32_t> d_err(1, "apk/err");
    check_cuda(cudaMemset(d_err.get(), 0, sizeof(uint32_t)), "apk/zero err");

    const uint32_t log2_T = host_log2_pow2(T);
    const uint32_t log2_Th = host_log2_pow2(Th);
    constexpr unsigned kBlock = 256U;

    for (uint32_t h0 = 0U; h0 < B_attn; h0 += h_alloc) {
        const uint32_t h_cnt = std::min<uint32_t>(h_alloc, B_attn - h0);
        const size_t roff = static_cast<size_t>(h0) * T;
        const size_t rcnt = static_cast<size_t>(h_cnt) * T;
        const size_t moff = static_cast<size_t>(h0) * tht;
        const size_t mcnt = static_cast<size_t>(h_cnt) * tht;

        check_cuda(cudaMemcpy(d_jp.get(), j_peak.data() + roff, rcnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "apk/H2D");
        check_cuda(cudaMemset(d_mpk.get(), 0, mcnt * sizeof(unsigned long long)), "apk/zero mpk");

        const unsigned grid = static_cast<unsigned>((rcnt + kBlock - 1ULL) / kBlock);
        attn_peak_route_witness_kernel<<<grid, kBlock>>>(
            rcnt, T, Th, log2_T, log2_Th, d_jp.get(),
            d_btri.get(), d_apk.get(), d_bpk.get(), d_dpk0.get(), d_dpk1.get(),
            d_mpk.get(), d_err.get());
        check_cuda(cudaGetLastError(), "apk/launch");

        const size_t rbytes = rcnt * sizeof(Fp);
        check_cuda(cudaMemcpy(bpk_tri.data() + roff, d_btri.get(), rbytes, cudaMemcpyDeviceToHost), "apk/D2H");
        check_cuda(cudaMemcpy(apk.data() + roff, d_apk.get(), rbytes, cudaMemcpyDeviceToHost), "apk/D2H");
        check_cuda(cudaMemcpy(bpk.data() + roff, d_bpk.get(), rbytes, cudaMemcpyDeviceToHost), "apk/D2H");
        check_cuda(cudaMemcpy(dpk0.data() + roff, d_dpk0.get(), rbytes, cudaMemcpyDeviceToHost), "apk/D2H");
        check_cuda(cudaMemcpy(dpk1.data() + roff, d_dpk1.get(), rbytes, cudaMemcpyDeviceToHost), "apk/D2H");
        check_cuda(cudaMemcpy(m_attn_peak.data() + moff, d_mpk.get(), mcnt * sizeof(Fp), cudaMemcpyDeviceToHost), "apk/D2H mpk");
    }

    uint32_t err = 0U;
    check_cuda(cudaMemcpy(&err, d_err.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "apk/D2H err");
    ARCHZKP_CHECK(err == 0U);
    return true;
}

void cuda_accumulate_histogram_fp(std::span<const Fp> values,
                                  uint32_t num_bins,
                                  std::span<uint64_t> counts_in_out) {
    const size_t n = values.size();
    if (n == 0ULL) return;
    ARCHZKP_CHECK(num_bins > 0U && counts_in_out.size() == num_bins);

    static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "uint64_t must match unsigned long long");
    DeviceBuf<unsigned long long> d_bins(num_bins, "hist/bins");
    DeviceBuf<uint32_t> d_oob(1, "hist/oob");
    check_cuda(cudaMemset(d_bins.get(), 0, static_cast<size_t>(num_bins) * sizeof(unsigned long long)), "hist/zero bins");
    check_cuda(cudaMemset(d_oob.get(), 0, sizeof(uint32_t)), "hist/zero oob");

    const size_t budget = std::max<size_t>(available_vram_budget(), 8ULL * 1024ULL * 1024ULL);
    const size_t max_elems = std::min<size_t>(32ULL * 1024ULL * 1024ULL, budget / sizeof(Fp));
    const size_t chunk = std::min<size_t>(n, std::max<size_t>(4096ULL, max_elems));
    DeviceBuf<Fp> d_vals(chunk, "hist/vals");

    constexpr unsigned kBlock = 256U;
    const bool use_smem = (num_bins <= 4096U);
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_vals.get(), values.data() + off, cnt * sizeof(Fp),
                              cudaMemcpyHostToDevice), "hist/H2D vals");
        const unsigned grid = static_cast<unsigned>(
            std::min<size_t>((cnt + kBlock - 1ULL) / kBlock, 2048ULL));
        if (use_smem) {
            accumulate_histogram_smem_kernel<<<grid, kBlock>>>(
                d_vals.get(), cnt, num_bins, d_bins.get(), d_oob.get());
        } else {
            accumulate_histogram_large_kernel<<<grid, kBlock>>>(
                d_vals.get(), cnt, num_bins, d_bins.get(), d_oob.get());
        }
        check_cuda(cudaGetLastError(), "hist/launch");
    }

    uint32_t oob = 0U;
    check_cuda(cudaMemcpy(&oob, d_oob.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "hist/D2H oob");
    if (oob != 0U) {
        throw std::runtime_error("CUDA histogram: witness value >= num_bins");
    }

    std::vector<uint64_t> delta(num_bins, 0ULL);
    check_cuda(cudaMemcpy(delta.data(), d_bins.get(),
                          static_cast<size_t>(num_bins) * sizeof(uint64_t), cudaMemcpyDeviceToHost),
               "hist/D2H bins");
    for (uint32_t b = 0U; b < num_bins; ++b) {
        counts_in_out[b] += delta[b];
    }
}

}  // namespace archzkp::cuda
