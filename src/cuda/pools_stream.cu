#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace archzkp::cuda {

namespace {

inline constexpr size_t kMinVramHeadroom = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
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
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    ~DeviceBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    T* get() const noexcept { return ptr; }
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

    uint8_t* acquire_scratch(size_t need, DeviceBuf<uint8_t>& temp_overflow) {
        if (need == 0ULL) return nullptr;
        if (need <= d_scratch_cap) return d_scratch;
        if (need <= kMaxRetainScratchBytes) {
            sync_streams();
            if (d_scratch != nullptr) {
                (void)cudaFree(d_scratch);
                d_scratch = nullptr;
                d_scratch_cap = 0ULL;
            }
            const size_t alloc_b = align256(std::max<size_t>(need, 16ULL << 20));
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_scratch), alloc_b), "pools/malloc d_scratch");
            d_scratch_cap = alloc_b;
            return d_scratch;
        }
        temp_overflow.alloc(need, "pools/malloc temp_scratch");
        return temp_overflow.get();
    }

    void sync_streams() noexcept {
        if (initialized) {
            for (int s = 0; s < 2; ++s) {
                if (streams[s] != nullptr) (void)cudaStreamSynchronize(streams[s]);
            }
        }
    }

    void release() noexcept {
        sync_streams();
        if (d_scratch != nullptr) {
            (void)cudaFree(d_scratch);
            d_scratch = nullptr;
            d_scratch_cap = 0ULL;
        }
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
// 1. Coalesced Warp/Block-Cooperative AuthFold Kernels (0 B Register Spills)
// ============================================================================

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

// ZC[18] Phase 1 Rounds r >= 1 (ExtField Qlo, Qhi, K_cur, Krev) contraction kernel (0 B spills).
__global__ __launch_bounds__(256) void attn_qk_tri_phase1_ext_eval_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t Th,
    uint32_t cur_D,
    uint32_t next_D,
    const ExtField* __restrict__ qlo,
    const ExtField* __restrict__ qhi,
    const ExtField* __restrict__ k_cur,
    const ExtField* __restrict__ krev,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    const size_t n_tasks = static_cast<size_t>(H) * next_D;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField loc0 = ExtField::zero();
    ExtField loc1 = ExtField::zero();
    ExtField loc2 = ExtField::zero();

    for (size_t ti = gid; ti < n_tasks; ti += stride) {
        const uint32_t h = static_cast<uint32_t>(ti / next_D);
        const uint32_t cp = static_cast<uint32_t>(ti - static_cast<size_t>(h) * next_D);
        const uint32_t c0 = 2U * cp;
        const uint32_t c1 = c0 + 1U;
        const ExtField* ql_h = qlo + static_cast<size_t>(h) * Th * cur_D;
        const ExtField* qh_h = qhi + static_cast<size_t>(h) * Th * cur_D;
        const ExtField* k_h = k_cur + static_cast<size_t>(h) * T * cur_D;
        const ExtField* kr_h = krev + static_cast<size_t>(h) * T * cur_D;

        ExtField a0 = ExtField::zero();
        ExtField a1 = ExtField::zero();
        ExtField a2 = ExtField::zero();

        {
            ExtField plo0 = ExtField::zero();
            ExtField plo1 = ExtField::zero();
            for (uint32_t a = 0U; a < Th; ++a) {
                const ExtField wb = eq_b[a];
                plo0 += wb * k_h[static_cast<size_t>(a) * cur_D + c0];
                plo1 += wb * k_h[static_cast<size_t>(a) * cur_D + c1];
                const ExtField ql0 = ql_h[static_cast<size_t>(a) * cur_D + c0];
                const ExtField ql1 = ql_h[static_cast<size_t>(a) * cur_D + c1];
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
                suf0 += wb * kr_h[static_cast<size_t>(b) * cur_D + c0];
                suf1 += wb * kr_h[static_cast<size_t>(b) * cur_D + c1];
            }
            for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                const uint32_t a = static_cast<uint32_t>(a_s);
                const ExtField qh0 = qh_h[static_cast<size_t>(a) * cur_D + c0];
                const ExtField qh1 = qh_h[static_cast<size_t>(a) * cur_D + c1];
                const ExtField qh2 = qh1 + (qh1 - qh0);
                const ExtField suf2 = suf1 + (suf1 - suf0);
                const ExtField wa = eq_a[a];
                a0 += wa * (suf0 * qh0);
                a1 += wa * (suf1 * qh1);
                a2 += wa * (suf2 * qh2);
                if (a > 0U) {
                    const ExtField wb = eq_b[a];
                    suf0 += wb * kr_h[static_cast<size_t>(a) * cur_D + c0];
                    suf1 += wb * kr_h[static_cast<size_t>(a) * cur_D + c1];
                }
            }
        }
        const ExtField wh = eq_h[h];
        loc0 += wh * a0;
        loc1 += wh * a1;
        loc2 += wh * a2;
    }

    const ExtField r0 = block_reduce_sum_ext(loc0, s_warp);
    __syncthreads();
    const ExtField r1 = block_reduce_sum_ext(loc1, s_warp);
    __syncthreads();
    const ExtField r2 = block_reduce_sum_ext(loc2, s_warp);
    if (threadIdx.x == 0U) {
        block_out[3U * blockIdx.x + 0U] = r0;
        block_out[3U * blockIdx.x + 1U] = r1;
        block_out[3U * blockIdx.x + 2U] = r2;
    }
}

// Warp-parallel ZC[18] Phase 1 Rounds r >= 1: 1 warp (32 lanes) per (h, cp), parallelizing across Th = T/2
// so later rounds (small H * next_D) saturate all H100 SMs with 0 B spills.
__global__ __launch_bounds__(256) void attn_qk_tri_phase1_ext_eval_warp_kernel(
    uint32_t H,
    uint32_t T,
    uint32_t Th,
    uint32_t cur_D,
    uint32_t next_D,
    const ExtField* __restrict__ qlo,
    const ExtField* __restrict__ qhi,
    const ExtField* __restrict__ k_cur,
    const ExtField* __restrict__ krev,
    const ExtField* __restrict__ eq_h,
    const ExtField* __restrict__ eq_a,
    const ExtField* __restrict__ eq_b,
    ExtField* __restrict__ block_out) {
    __shared__ ExtField s_warp[8];
    const size_t n_tasks = static_cast<size_t>(H) * next_D;
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const size_t total_warps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5U;
    const uint32_t lane = threadIdx.x & 31U;

    ExtField loc0 = ExtField::zero();
    ExtField loc1 = ExtField::zero();
    ExtField loc2 = ExtField::zero();

    for (size_t ti = warp_id; ti < n_tasks; ti += total_warps) {
        const uint32_t h = static_cast<uint32_t>(ti / next_D);
        const uint32_t cp = static_cast<uint32_t>(ti - static_cast<size_t>(h) * next_D);
        const uint32_t c0 = 2U * cp;
        const uint32_t c1 = c0 + 1U;
        const ExtField* ql_h = qlo + static_cast<size_t>(h) * Th * cur_D;
        const ExtField* qh_h = qhi + static_cast<size_t>(h) * Th * cur_D;
        const ExtField* k_h = k_cur + static_cast<size_t>(h) * T * cur_D;
        const ExtField* kr_h = krev + static_cast<size_t>(h) * T * cur_D;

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
                        v0 = eq_b[a] * k_h[static_cast<size_t>(a) * cur_D + c0];
                    }
                    plo0 = carry0 + warp_inclusive_scan_ext(v0, lane);
                    carry0 = warp_broadcast_ext(plo0, 31);
                }
                ExtField plo1 = ExtField::zero();
                {
                    ExtField v1 = ExtField::zero();
                    if (a < Th) {
                        v1 = eq_b[a] * k_h[static_cast<size_t>(a) * cur_D + c1];
                    }
                    plo1 = carry1 + warp_inclusive_scan_ext(v1, lane);
                    carry1 = warp_broadcast_ext(plo1, 31);
                }
                if (a < Th) {
                    const ExtField wha = eq_h[h] * eq_a[a];
                    const ExtField ql0 = ql_h[static_cast<size_t>(a) * cur_D + c0];
                    const ExtField ql1 = ql_h[static_cast<size_t>(a) * cur_D + c1];
                    loc0 += wha * (plo0 * ql0);
                    loc1 += wha * (plo1 * ql1);
                    loc2 += wha * ((plo1 + (plo1 - plo0)) * (ql1 + (ql1 - ql0)));
                }
            }
        }
        // Upper half: base sum over [Th, T) + exclusive suffix scan along a = Th-1..0
        {
            ExtField base0 = ExtField::zero();
            ExtField base1 = ExtField::zero();
            for (uint32_t b = Th + lane; b < T; b += 32U) {
                const ExtField wb = eq_b[b];
                base0 += wb * kr_h[static_cast<size_t>(b) * cur_D + c0];
                base1 += wb * kr_h[static_cast<size_t>(b) * cur_D + c1];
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
                        u0 = eq_b[a] * kr_h[static_cast<size_t>(a) * cur_D + c0];
                    }
                    const ExtField s0 = warp_inclusive_scan_ext(u0, lane);
                    suf0 = carry0 + (s0 - u0);
                    carry0 += warp_broadcast_ext(s0, 31);
                }
                ExtField suf1 = ExtField::zero();
                {
                    ExtField u1 = ExtField::zero();
                    if (i < Th) {
                        u1 = eq_b[a] * kr_h[static_cast<size_t>(a) * cur_D + c1];
                    }
                    const ExtField s1 = warp_inclusive_scan_ext(u1, lane);
                    suf1 = carry1 + (s1 - u1);
                    carry1 += warp_broadcast_ext(s1, 31);
                }
                if (i < Th) {
                    const ExtField wha = eq_h[h] * eq_a[a];
                    const ExtField qh0 = qh_h[static_cast<size_t>(a) * cur_D + c0];
                    const ExtField qh1 = qh_h[static_cast<size_t>(a) * cur_D + c1];
                    loc0 += wha * (suf0 * qh0);
                    loc1 += wha * (suf1 * qh1);
                    loc2 += wha * ((suf1 + (suf1 - suf0)) * (qh1 + (qh1 - qh0)));
                }
            }
        }
    }

    const ExtField r0 = block_reduce_sum_ext(loc0, s_warp);
    __syncthreads();
    const ExtField r1 = block_reduce_sum_ext(loc1, s_warp);
    __syncthreads();
    const ExtField r2 = block_reduce_sum_ext(loc2, s_warp);
    if (threadIdx.x == 0U) {
        block_out[3U * blockIdx.x + 0U] = r0;
        block_out[3U * blockIdx.x + 1U] = r1;
        block_out[3U * blockIdx.x + 2U] = r2;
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
    }

    const int64_t acc_yn =
        static_cast<int64_t>(n_mid[i]) * static_cast<int64_t>(gamma[(u_loc << log2_D) + c]);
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
    if (qr >= (1U << 24)) atomicOr(err_flag, 1U);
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

    out.r_qkd[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(r_qk[src_ij]));
    const uint32_t ui = u_idx[src_ij];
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

    if (b_tri == 1U) {
        if (t < jp + b_t_hi) {
            atomicOr(err_flag, 1U);
            return;
        }
        const uint32_t apk = (b_t_hi == 0U) ? t : (T - 1U - t);
        const uint32_t bpk = (b_t_hi == 0U) ? jp : (T - 1U - jp);
        const uint32_t dpk = t - jp - b_t_hi;
        apk_out[ht] = Fp::from_raw_unchecked(apk);
        bpk_out[ht] = Fp::from_raw_unchecked(bpk);
        dpk0[ht] = Fp::from_raw_unchecked(dpk & 0xFFFFU);
        dpk1[ht] = Fp::from_raw_unchecked((dpk >> 16) & 0xFFU);
        const size_t dst_ab = (((h_loc << log2_Th) + apk) << log2_T) + bpk;
        atomicAdd(&m_attn_peak_u64[dst_ab], 1ULL);
    } else {
        apk_out[ht] = Fp::zero();
        bpk_out[ht] = Fp::zero();
        dpk0[ht] = Fp::zero();
        dpk1[ht] = Fp::zero();
    }
}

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

}  // namespace

void cuda_pools_release_scratch() noexcept {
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
    PoolsStreamSyncGuard guard{ctx};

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

    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqc = ba.take<ExtField>(D);
    uint8_t* d_w[2] = {ba.take<uint8_t>(chunk_in_b), ba.take<uint8_t>(chunk_in_b)};
    ExtField* d_out[2] = {ba.take<ExtField>(static_cast<size_t>(r_alloc) * D),
                          ba.take<ExtField>(static_cast<size_t>(r_alloc) * D)};

    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_fold1/H2D eq_c");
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
        const unsigned grid = static_cast<unsigned>((total_rk + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        auth_fold_w_packed_1axis_kernel<<<grid, kBlock, 0, ctx.streams[slot]>>>(
            d_w[slot], total_rk, D, d_eqc, d_out[slot]);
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
static void fold_w_dual(const WeightT* weights,
                        bool device_source,
                        uint32_t R_cap,
                        uint32_t D,
                        std::span<const ExtField> eq_emb_c,
                        std::span<const ExtField> eq_mm_c,
                        std::span<ExtField> out_emb,
                        std::span<ExtField> out_mm,
                        GpuLinBarCache* retain_cache,
                        std::span<const uint32_t> first_op = {}) {
    if (R_cap == 0U || D == 0U) return;
    const bool scatter_mm = !first_op.empty();
    const size_t row_elems = static_cast<size_t>(D) * D *
                             (std::is_same_v<WeightT, uint8_t> ? 3ULL : 1ULL);
    const size_t in_per_row = row_elems * sizeof(WeightT);
    const size_t out_per_row = static_cast<size_t>(D) * sizeof(ExtField);
    const size_t fold_elems = static_cast<size_t>(R_cap) * D;
    ARCHZKP_CHECK(weights != nullptr && eq_emb_c.size() == D && eq_mm_c.size() == D);
    ARCHZKP_CHECK(out_emb.size() == fold_elems);
    ARCHZKP_CHECK(scatter_mm ? (first_op.size() == R_cap && out_mm.size() % D == 0ULL)
                            : out_mm.size() == fold_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    ExtField* d_retained = nullptr;
    const size_t fold_bytes = fold_elems * sizeof(ExtField);
    if (retain_cache != nullptr && cuda_pools_free_vram_bytes() >= fold_bytes + (512ULL << 20)) {
        if (retain_cache->impl == nullptr) retain_cache->impl = new GpuLinBarCacheImpl();
        auto& cache = *static_cast<GpuLinBarCacheImpl*>(retain_cache->impl);
        if (cache.d_w_bar != nullptr) {
            (void)cudaFree(cache.d_w_bar);
            cache.d_w_bar = nullptr;
        }
        if (cudaMalloc(&cache.d_w_bar, fold_bytes) == cudaSuccess) {
            cache.w_R = R_cap;
            cache.w_D = D;
            d_retained = cache.d_w_bar;
        } else {
            (void)cudaGetLastError();
        }
    }

    const size_t input_limit = std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / in_per_row);
    const size_t output_limit = std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_row);
    const uint32_t r_alloc = static_cast<uint32_t>(std::min<size_t>(
        R_cap, device_source ? output_limit : std::min(input_limit, output_limit)));
    const size_t chunk_in_elems = device_source ? 0ULL : static_cast<size_t>(r_alloc) * row_elems;
    const size_t chunk_in_bytes = chunk_in_elems * sizeof(WeightT);
    const size_t chunk_out_elems = static_cast<size_t>(r_alloc) * D;
    const size_t chunk_out_bytes = chunk_out_elems * sizeof(ExtField);
    const bool pin_in = !device_source && chunk_in_bytes <= PoolsGpuContext::kMaxPinInBytes;
    const bool pin_out = chunk_out_bytes <= PoolsGpuContext::kMaxPinOutBytes;
    ARCHZKP_CHECK(!scatter_mm || pin_out);
    if (pin_in) ctx.ensure_pin_in(chunk_in_bytes);
    if (pin_out) {
        ctx.ensure_pin_out0(chunk_out_bytes);
        ctx.ensure_pin_out1(chunk_out_bytes);
    }

    const size_t need_dev = 2ULL * align256(out_per_row) +
        2ULL * (align256(chunk_in_bytes) + align256(chunk_out_bytes) +
                (d_retained == nullptr ? align256(chunk_out_bytes) : 0ULL));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eq_emb = ba.take<ExtField>(D);
    ExtField* d_eq_mm = ba.take<ExtField>(D);
    WeightT* d_weights[2] = {ba.take<WeightT>(chunk_in_elems), ba.take<WeightT>(chunk_in_elems)};
    ExtField* d_emb[2] = {ba.take<ExtField>(chunk_out_elems), ba.take<ExtField>(chunk_out_elems)};
    ExtField* d_mm[2] = {
        d_retained == nullptr ? ba.take<ExtField>(chunk_out_elems) : nullptr,
        d_retained == nullptr ? ba.take<ExtField>(chunk_out_elems) : nullptr,
    };
    check_cuda(cudaMemcpyAsync(d_eq_emb, eq_emb_c.data(), out_per_row,
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_dual/H2D eq_emb");
    check_cuda(cudaMemcpyAsync(d_eq_mm, eq_mm_c.data(), out_per_row,
                               cudaMemcpyHostToDevice, ctx.streams[0]), "w_dual/H2D eq_mm");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "w_dual/sync eq");

    bool pending[2] = {false, false};
    uint32_t pending_row[2]{}, pending_count[2]{};
    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "w_dual/evSync");
        if (pin_out) {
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
                        std::memcpy(out_mm.data() + dst, src, out_per_row);
                    }
                }
            } else {
                parallel_host_memcpy_omp(out_mm.data() + off, ctx.h_pin_out1[slot], bytes);
            }
        }
        pending[slot] = false;
    };

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    int slot = 0;
    for (uint32_t r0 = 0; r0 < R_cap; r0 += r_alloc) {
        flush_slot(slot);
        const uint32_t count = std::min(r_alloc, R_cap - r0);
        const WeightT* src = weights + static_cast<size_t>(r0) * row_elems;
        const cudaStream_t stream = ctx.streams[slot];
        if (!device_source) {
            const size_t bytes = static_cast<size_t>(count) * in_per_row;
            if (pin_in) {
                parallel_host_memcpy_omp(ctx.h_pin_in[slot], src, bytes);
                src = reinterpret_cast<const WeightT*>(ctx.h_pin_in[slot]);
            }
            check_cuda(cudaMemcpyAsync(d_weights[slot], src, bytes, cudaMemcpyHostToDevice, stream), "w_dual/H2D w");
            src = d_weights[slot];
        }
        const size_t off = static_cast<size_t>(r0) * D;
        const size_t elems = static_cast<size_t>(count) * D;
        ExtField* d_mm_dst = d_retained != nullptr ? d_retained + off : d_mm[slot];
        const unsigned grid = static_cast<unsigned>((elems + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        if constexpr (std::is_same_v<WeightT, uint8_t>) {
            auth_fold_w_packed_1axis_pair_kernel<<<grid, kBlock, 0, stream>>>(
                src, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_dst);
        } else {
            auth_fold_w_fp_1axis_pair_kernel<<<grid, kBlock, 0, stream>>>(
                src, elems, D, d_eq_emb, d_eq_mm, d_emb[slot], d_mm_dst);
        }
        check_cuda(cudaGetLastError(), "w_dual/launch");
        void* h_emb = pin_out ? static_cast<void*>(ctx.h_pin_out0[slot]) : out_emb.data() + off;
        void* h_mm = pin_out ? static_cast<void*>(ctx.h_pin_out1[slot]) : out_mm.data() + off;
        const size_t bytes = elems * sizeof(ExtField);
        check_cuda(cudaMemcpyAsync(h_emb, d_emb[slot], bytes, cudaMemcpyDeviceToHost, stream), "w_dual/D2H emb");
        check_cuda(cudaMemcpyAsync(h_mm, d_mm_dst, bytes, cudaMemcpyDeviceToHost, stream), "w_dual/D2H mm");
        check_cuda(cudaEventRecord(ctx.done_ev[slot], stream), "w_dual/evRec");
        pending[slot] = true;
        pending_row[slot] = r0;
        pending_count[slot] = count;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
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
    fold_w_dual(w_packed.data(), false, R_cap, D, eq_emb_c, eq_mm_c, out_emb_rd, out_mm_rd, retain_mm_cache_opt);
}

void cuda_auth_fold_w_dev_fp_dual_1axis(const Fp* d_st_w,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_emb_c,
                                        std::span<const ExtField> eq_mm_c,
                                        std::span<ExtField> out_emb_rd,
                                        std::span<ExtField> out_mm_rd,
                                        GpuLinBarCache* retain_mm_cache_opt) {
    fold_w_dual(d_st_w, true, R_cap, D, eq_emb_c, eq_mm_c, out_emb_rd, out_mm_rd, retain_mm_cache_opt);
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
    fold_w_dual(w_fp.data(), false, R_cap, D, eq_emb_c, eq_mm_c, out_emb_rd, out_mm_rd, retain_mm_cache_opt);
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
                              GpuLinBarCache& cache) {
    ARCHZKP_CHECK(!first_op.empty());
    const uint32_t R_cap = static_cast<uint32_t>(first_op.size());
    if (d_st_w != nullptr || w_packed.empty()) {
        ARCHZKP_CHECK(d_st_w != nullptr || w_fp.size() == static_cast<size_t>(R_cap) * D * D);
        const Fp* weights = d_st_w != nullptr ? d_st_w : w_fp.data();
        fold_w_dual(weights, d_st_w != nullptr, R_cap, D, eq_emb_c, eq_mm_c,
                    out_emb, out_mm, &cache, first_op);
    } else {
        ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * D * D * 3ULL);
        fold_w_dual(w_packed.data(), false, R_cap, D, eq_emb_c, eq_mm_c,
                    out_emb, out_mm, &cache, first_op);
    }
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
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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
                                 std::span<ExtField> out_a) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
    ARCHZKP_CHECK(src_abc.size() == static_cast<size_t>(A) * bc);
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C && out_a.size() == A);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    const size_t slice_bytes = bc * sizeof(IntT);
    const uint32_t a_lim_in = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinInBytes / slice_bytes));
    const uint32_t a_lim_out = static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / sizeof(ExtField)));
    const uint32_t a_alloc = std::min<uint32_t>(A, std::min<uint32_t>(a_lim_in, a_lim_out));
    const size_t chunk_in_b = static_cast<size_t>(a_alloc) * slice_bytes;
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * sizeof(ExtField);
    const bool use_pinned = (chunk_in_b <= PoolsGpuContext::kMaxPinInBytes &&
                             chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + align256(chunk_out_b));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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
        const size_t in_b = static_cast<size_t>(a_cnt) * slice_bytes;
        const size_t out_b = static_cast<size_t>(a_cnt) * sizeof(ExtField);
        if (use_pinned) {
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
                           std::span<ExtField> out_a) {
    run_auth_fold_int_bc<int32_t>(src_abc, A, B, C, eq_b, eq_c, out_a);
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

void cuda_auth_fold_dev_fp_bc(const Fp* d_src_abc,
                              uint32_t A,
                              uint32_t B,
                              uint32_t C,
                              std::span<const ExtField> eq_b,
                              std::span<const ExtField> eq_c,
                              std::span<ExtField> out_a) {
    if (A == 0U || B == 0U || C == 0U) return;
    ARCHZKP_CHECK(d_src_abc != nullptr);
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C && out_a.size() == A);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    const size_t out_b = static_cast<size_t>(A) * sizeof(ExtField);
    const size_t need_dev = align256(static_cast<size_t>(B) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(C) * sizeof(ExtField)) +
                            align256(out_b);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(B);
    ExtField* d_eqc = ba.take<ExtField>(C);
    ExtField* d_out = ba.take<ExtField>(A);

    check_cuda(cudaMemcpyAsync(d_eqb, eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_dev_bc/H2D eq_b");
    check_cuda(cudaMemcpyAsync(d_eqc, eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_dev_bc/H2D eq_c");
    auth_fold_fp_bc_kernel<<<A, 256U, 0, ctx.streams[0]>>>(
        d_src_abc, A, B, C, d_eqb, d_eqc, d_out);
    check_cuda(cudaGetLastError(), "fold_dev_bc/launch");
    check_cuda(cudaMemcpyAsync(out_a.data(), d_out, out_b,
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "fold_dev_bc/D2H out");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_dev_bc/sync");
    guard.active = false;
}

void cuda_auth_fold_x_bar_dev_fp_b(const Fp* d_x_fp,
                                   uint32_t S_cap,
                                   uint32_t T,
                                   uint32_t D,
                                   std::span<const ExtField> eq_t,
                                   std::span<ExtField> out_sd,
                                   GpuLinBarCache* retain_x_cache_opt) {
    if (S_cap == 0U || T == 0U || D == 0U) return;
    ARCHZKP_CHECK(d_x_fp != nullptr);
    const size_t bc = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t total_out_elems = static_cast<size_t>(S_cap) * D;
    ARCHZKP_CHECK(eq_t.size() == T && out_sd.size() == total_out_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    ExtField* d_x_bar_retained = nullptr;
    if (retain_x_cache_opt != nullptr) {
        const size_t xbar_bytes = total_out_elems * sizeof(ExtField);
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
            }
        }
    }

    const size_t out_per_a = static_cast<size_t>(D) * sizeof(ExtField);
    const uint32_t a_lim_out =
        static_cast<uint32_t>(std::max<size_t>(1ULL, PoolsGpuContext::kMaxPinOutBytes / out_per_a));
    const uint32_t a_alloc = std::min<uint32_t>(S_cap, a_lim_out);
    const size_t chunk_out_b = static_cast<size_t>(a_alloc) * out_per_a;
    const bool use_pinned = (chunk_out_b <= PoolsGpuContext::kMaxPinOutBytes);
    if (use_pinned) {
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(T) * sizeof(ExtField)) +
                            2ULL * (d_x_bar_retained == nullptr ? align256(chunk_out_b) : 0ULL);
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(T);
    ExtField* d_out[2] = {
        (d_x_bar_retained == nullptr) ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
        (d_x_bar_retained == nullptr) ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
    };

    check_cuda(cudaMemcpyAsync(d_eqb, eq_t.data(), static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_dev_b/H2D eq_b");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_dev_b/sync eq_b");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_dev_b/evSync");
        if (use_pinned) {
            parallel_host_memcpy_omp(out_sd.data() + static_cast<size_t>(pend_a0[slot]) * D,
                                     ctx.h_pin_out0[slot],
                                     static_cast<size_t>(pend_cnt[slot]) * out_per_a);
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (uint32_t a0 = 0U; a0 < S_cap; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, S_cap - a0);
        const size_t total = static_cast<size_t>(a_cnt) * D;
        const size_t out_b = total * sizeof(ExtField);
        ExtField* d_dst = (d_x_bar_retained != nullptr)
                              ? (d_x_bar_retained + static_cast<size_t>(a0) * D)
                              : d_out[slot];
        const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
        auth_fold_fp_b_kernel<<<grid, kBlock, 0, ctx.streams[slot]>>>(
            d_x_fp + static_cast<size_t>(a0) * bc, a_cnt, T, D, d_eqb, d_dst);
        check_cuda(cudaGetLastError(), "fold_dev_b/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_dst, out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_dev_b/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_sd.data() + static_cast<size_t>(a0) * D, d_dst,
                                       out_b, cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_dev_b/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "fold_dev_b/evRec");
        pending[slot] = true;
        pend_a0[slot] = a0;
        pend_cnt[slot] = a_cnt;
        slot ^= 1;
    }
    flush_slot(0);
    flush_slot(1);
    guard.active = false;
}

void cuda_auth_fold_x_bar_b(std::span<const int32_t> x_src,
                            uint32_t S_cap,
                            uint32_t T,
                            uint32_t D,
                            std::span<const ExtField> eq_t,
                            std::span<ExtField> out_sd,
                            GpuLinBarCache* retain_x_cache_opt) {
    if (S_cap == 0U || T == 0U || D == 0U) return;
    const size_t bc = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t total_out_elems = static_cast<size_t>(S_cap) * D;
    ARCHZKP_CHECK(x_src.size() == static_cast<size_t>(S_cap) * bc);
    ARCHZKP_CHECK(eq_t.size() == T && out_sd.size() == total_out_elems);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    ExtField* d_x_bar_retained = nullptr;
    if (retain_x_cache_opt != nullptr) {
        const size_t xbar_bytes = total_out_elems * sizeof(ExtField);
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
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_in_b);
        ctx.ensure_pin_out0(chunk_out_b);
    }

    const size_t need_dev = align256(static_cast<size_t>(T) * sizeof(ExtField)) +
                            2ULL * (align256(chunk_in_b) + (d_x_bar_retained == nullptr ? align256(chunk_out_b) : 0ULL));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqb = ba.take<ExtField>(T);
    int32_t* d_src[2] = {ba.take<int32_t>(static_cast<size_t>(a_alloc) * bc),
                         ba.take<int32_t>(static_cast<size_t>(a_alloc) * bc)};
    ExtField* d_out[2] = {
        (d_x_bar_retained == nullptr) ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
        (d_x_bar_retained == nullptr) ? ba.take<ExtField>(static_cast<size_t>(a_alloc) * D) : nullptr,
    };

    check_cuda(cudaMemcpyAsync(d_eqb, eq_t.data(), static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "fold_b/H2D eq_b");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "fold_b/sync eq_b");

    constexpr unsigned kBlock = 256U;
    bool pending[2] = {false, false};
    uint32_t pend_a0[2] = {0U, 0U};
    uint32_t pend_cnt[2] = {0U, 0U};

    auto flush_slot = [&](int slot) {
        if (!pending[slot]) return;
        check_cuda(cudaEventSynchronize(ctx.done_ev[slot]), "fold_b/evSync");
        if (use_pinned) {
            parallel_host_memcpy_omp(out_sd.data() + static_cast<size_t>(pend_a0[slot]) * D,
                                     ctx.h_pin_out0[slot],
                                     static_cast<size_t>(pend_cnt[slot]) * out_per_a);
        }
        pending[slot] = false;
    };

    int slot = 0;
    for (uint32_t a0 = 0U; a0 < S_cap; a0 += a_alloc) {
        flush_slot(slot);
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, S_cap - a0);
        const size_t in_b = static_cast<size_t>(a_cnt) * slice_bytes;
        const size_t total = static_cast<size_t>(a_cnt) * D;
        const size_t out_b = total * sizeof(ExtField);
        if (use_pinned) {
            parallel_host_memcpy_omp(ctx.h_pin_in[slot],
                                     x_src.data() + static_cast<size_t>(a0) * bc, in_b);
            check_cuda(cudaMemcpyAsync(d_src[slot], ctx.h_pin_in[slot], in_b,
                                       cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_b/H2D src");
        } else {
            check_cuda(cudaMemcpyAsync(d_src[slot], x_src.data() + static_cast<size_t>(a0) * bc,
                                       in_b, cudaMemcpyHostToDevice, ctx.streams[slot]), "fold_b/H2D src");
        }
        ExtField* d_dst = (d_x_bar_retained != nullptr)
                              ? (d_x_bar_retained + static_cast<size_t>(a0) * D)
                              : d_out[slot];
        const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
        auth_fold_i32_b_kernel<<<grid, kBlock, 0, ctx.streams[slot]>>>(
            d_src[slot], a_cnt, T, D, d_eqb, d_dst);
        check_cuda(cudaGetLastError(), "fold_b/launch");
        if (use_pinned) {
            check_cuda(cudaMemcpyAsync(ctx.h_pin_out0[slot], d_dst, out_b,
                                       cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_b/D2H out");
        } else {
            check_cuda(cudaMemcpyAsync(out_sd.data() + static_cast<size_t>(a0) * D, d_dst,
                                       out_b, cudaMemcpyDeviceToHost, ctx.streams[slot]), "fold_b/D2H out");
        }
        check_cuda(cudaEventRecord(ctx.done_ev[slot], ctx.streams[slot]), "fold_b/evRec");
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
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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

bool cuda_compute_lin_p_mm_from_cache(const GpuLinBarCache& cache,
                                      uint32_t I_mm,
                                      uint32_t D,
                                      std::span<const uint32_t> src_X,
                                      std::span<const uint32_t> wid,
                                      std::span<ExtField> out_p_mm) {
    if (!cache.has_x_bar() || !cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_D != D || ci->w_D != D) return false;
    if (I_mm == 0U) return true;
    ARCHZKP_CHECK(src_X.size() == I_mm && wid.size() == I_mm && out_p_mm.size() == I_mm);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    const size_t need_dev = 2ULL * align256(static_cast<size_t>(I_mm) * sizeof(uint32_t)) +
                            align256(static_cast<size_t>(I_mm) * sizeof(ExtField));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    uint32_t* d_sx = ba.take<uint32_t>(I_mm);
    uint32_t* d_wid = ba.take<uint32_t>(I_mm);
    ExtField* d_out = ba.take<ExtField>(I_mm);

    check_cuda(cudaMemcpyAsync(d_sx, src_X.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "pmm/H2D sx");
    check_cuda(cudaMemcpyAsync(d_wid, wid.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "pmm/H2D wid");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const unsigned grid = (I_mm + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    gather_and_dot_mm_bars_kernel<<<grid, kBlock, 0, ctx.streams[0]>>>(
        ci->d_x_bar, ci->d_w_bar, d_sx, d_wid, I_mm, D, d_out);
    check_cuda(cudaGetLastError(), "pmm/launch");
    check_cuda(cudaMemcpyAsync(out_p_mm.data(), d_out, static_cast<size_t>(I_mm) * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "pmm/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "pmm/sync");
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
                                  std::span<ExtField> out_x_tilde) {
    if (!cache.has_x_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->x_S != S_cap || ci->x_D != D) return false;
    if (S_cap == 0U) return true;
    ARCHZKP_CHECK(eq_k.size() == D && out_x_tilde.size() == S_cap);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(S_cap) * sizeof(ExtField));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(S_cap);

    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xtilde/H2D eq_k");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const unsigned grid = (S_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    auth_fold_ext_b_kernel<<<grid, kBlock, 0, ctx.streams[0]>>>(ci->d_x_bar, S_cap, D, d_eqk, d_out);
    check_cuda(cudaGetLastError(), "xtilde/launch");
    check_cuda(cudaMemcpyAsync(out_x_tilde.data(), d_out, static_cast<size_t>(S_cap) * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "xtilde/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "xtilde/sync");
    guard.active = false;
    return true;
}

bool cuda_fold_wb_tilde_from_cache(const GpuLinBarCache& cache,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<ExtField> out_wb_tilde) {
    if (!cache.has_w_bar()) return false;
    const auto* ci = static_cast<const GpuLinBarCacheImpl*>(cache.impl);
    if (ci->w_R != R_cap || ci->w_D != D) return false;
    if (R_cap == 0U) return true;
    ARCHZKP_CHECK(eq_k.size() == D && out_wb_tilde.size() == R_cap);

    auto& ctx = pools_ctx();
    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    const size_t need_dev = align256(static_cast<size_t>(D) * sizeof(ExtField)) +
                            align256(static_cast<size_t>(R_cap) * sizeof(ExtField));
    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqk = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(R_cap);

    check_cuda(cudaMemcpyAsync(d_eqk, eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "wbtilde/H2D eq_k");
    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const unsigned grid = (R_cap + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    auth_fold_ext_b_kernel<<<grid, kBlock, 0, ctx.streams[0]>>>(ci->d_w_bar, R_cap, D, d_eqk, d_out);
    check_cuda(cudaGetLastError(), "wbtilde/launch");
    check_cuda(cudaMemcpyAsync(out_wb_tilde.data(), d_out, static_cast<size_t>(R_cap) * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "wbtilde/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "wbtilde/sync");
    guard.active = false;
    return true;
}

bool cuda_auth_fold_x_logit_t_dev_fp(const Fp* d_x_sub,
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
                            ((need_dev <= PoolsGpuContext::kMaxRetainScratchBytes) ? ctx.d_scratch_cap : 0ULL);
    if (eff_free < need_dev + (64ULL << 20)) {
        return false;
    }

    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    PoolsStreamSyncGuard guard{ctx};

    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
    ExtField* d_eqbv = ba.take<ExtField>(B_V);
    ExtField* d_eqlc = ba.take<ExtField>(D);
    ExtField* d_out = ba.take<ExtField>(T);

    check_cuda(cudaMemcpyAsync(d_eqbv, eq_bv.data(), static_cast<size_t>(B_V) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog_fp/H2D bv");
    check_cuda(cudaMemcpyAsync(d_eqlc, eq_lc.data(), static_cast<size_t>(D) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.streams[0]), "xlog_fp/H2D lc");
    auth_fold_x_logit_t_dev_fp_kernel<<<T, 256U, 0, ctx.streams[0]>>>(d_x_sub, B_V, T, D, V_tok, d_eqbv, d_eqlc, d_out);
    check_cuda(cudaGetLastError(), "xlog_fp/launch");
    check_cuda(cudaMemcpyAsync(out_t.data(), d_out, static_cast<size_t>(T) * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.streams[0]), "xlog_fp/D2H");
    check_cuda(cudaStreamSynchronize(ctx.streams[0]), "xlog_fp/sync");
    guard.active = false;
    return true;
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
                            ((min_need <= PoolsGpuContext::kMaxRetainScratchBytes) ? ctx.d_scratch_cap : 0ULL);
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
    std::vector<ExtField> out1;
    PoolsStreamSyncGuard guard{ctx};
    if (use_pinned) {
        ctx.ensure_pin_in(chunk_bytes);
    }

    BumpAlloc ba{ctx.acquire_scratch(need_dev, overflow), 0ULL};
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
    ab = {true, ile[0], a_eq[0] * b_eq[0]};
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
                            ((need_bytes <= PoolsGpuContext::kMaxRetainScratchBytes) ? ctx.d_scratch_cap : 0ULL);
    if (eff_free < need_bytes + (256ULL << 20)) {
        return false;
    }

    ctx.ensure_streams();
    DeviceBuf<uint8_t> overflow;
    std::array<ExtField, 4> round_evals{};
    PoolsStreamSyncGuard guard{ctx};
    cudaStream_t st = ctx.streams[0];

    BumpAlloc ba{ctx.acquire_scratch(need_bytes, overflow), 0ULL};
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
                H, T, Th, cur_D, next_D, cur_qlo, cur_qhi, cur_kcur, cur_krev, d_eqh, d_eqa, d_eqb, d_bout);
        } else {
            nb = static_cast<unsigned>(std::min<size_t>(kMaxBlocks, (n_tasks + 255ULL) / 256ULL));
            attn_qk_tri_phase1_ext_eval_kernel<<<nb, 256U, 0, st>>>(
                H, T, Th, cur_D, next_D, cur_qlo, cur_qhi, cur_kcur, cur_krev, d_eqh, d_eqa, d_eqb, d_bout);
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
    if (ab != nullptr && cuda_pools_free_vram_bytes() >= (8ULL << 30) &&
        attn_ab_scratch_bytes(q_out, k_out, Th) <= 2ULL * align256(i32_bytes)) {
        endpoints = fold_attn_qk_ab(
            H, T, l_D, eq_a, eq_b, d_eqh, d_eqa, d_eqb,
            endpoints, {nxt_qlo, nxt_qhi, nxt_kcur, nxt_krev},
            BumpAlloc{reinterpret_cast<uint8_t*>(d_qh), 0ULL}, commit_round, *ab, ctx);
        q_out = k_out = H;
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
