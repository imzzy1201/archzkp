#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace archzkp::cuda {

namespace {

inline constexpr size_t kMinVramHeadroom = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxFastChunkBytes = 2048ULL * 1024ULL * 1024ULL;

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
    const size_t cap = (free_b >= (8ULL << 30)) ? kMaxFastChunkBytes : kMaxChunkBytes;
    return std::min<size_t>(cap, (free_b - kMinVramHeadroom) / 2ULL);
}

struct PoolsPinnedStagePool {
    static constexpr size_t kSlotBytes = 32ULL * 1024ULL * 1024ULL;
    std::mutex mu;
    bool initialized = false;
    uint8_t* slots[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t events[2] = {nullptr, nullptr};

    void ensure_init() {
        if (initialized) return;
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaHostAlloc(&slots[i], kSlotBytes, cudaHostAllocDefault), "pools cudaHostAlloc");
            check_cuda(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming), "pools cudaEventCreate");
        }
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamDefault), "pools cudaStreamCreate");
        initialized = true;
    }
};

PoolsPinnedStagePool& pools_pinned_pool() {
    static PoolsPinnedStagePool* inst = new PoolsPinnedStagePool();
    return *inst;
}

void h2d_fast(void* d_dst, const void* h_src, size_t bytes, const char* what) {
    if (bytes == 0ULL) return;
    if (bytes <= (2ULL << 20)) {
        check_cuda(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice), what);
        return;
    }
    auto& pool = pools_pinned_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    auto* dst_b = static_cast<uint8_t*>(d_dst);
    const auto* src_b = static_cast<const uint8_t*>(h_src);
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (size_t off = 0ULL; off < bytes; off += PoolsPinnedStagePool::kSlotBytes) {
        const size_t chunk = std::min(PoolsPinnedStagePool::kSlotBytes, bytes - off);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            slot_pending[cur] = false;
        }
        parallel_host_memcpy_omp(pool.slots[cur], src_b + off, chunk);
        check_cuda(cudaMemcpyAsync(dst_b + off, pool.slots[cur], chunk, cudaMemcpyHostToDevice, pool.stream), what);
        check_cuda(cudaEventRecord(pool.events[cur], pool.stream), what);
        slot_pending[cur] = true;
        cur ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        if (slot_pending[i]) {
            check_cuda(cudaEventSynchronize(pool.events[i]), what);
        }
    }
}

void d2h_fast(void* h_dst, const void* d_src, size_t bytes, const char* what) {
    if (bytes == 0ULL) return;
    if (bytes <= (2ULL << 20)) {
        check_cuda(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost), what);
        return;
    }
    auto& pool = pools_pinned_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    auto* dst_b = static_cast<uint8_t*>(h_dst);
    const auto* src_b = static_cast<const uint8_t*>(d_src);
    size_t pending_off[2] = {0ULL, 0ULL};
    size_t pending_len[2] = {0ULL, 0ULL};
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (size_t off = 0ULL; off < bytes; off += PoolsPinnedStagePool::kSlotBytes) {
        const size_t chunk = std::min(PoolsPinnedStagePool::kSlotBytes, bytes - off);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            parallel_host_memcpy_omp(dst_b + pending_off[cur], pool.slots[cur], pending_len[cur]);
            slot_pending[cur] = false;
        }
        check_cuda(cudaMemcpyAsync(pool.slots[cur], src_b + off, chunk, cudaMemcpyDeviceToHost, pool.stream), what);
        check_cuda(cudaEventRecord(pool.events[cur], pool.stream), what);
        pending_off[cur] = off;
        pending_len[cur] = chunk;
        slot_pending[cur] = true;
        cur ^= 1;
    }
    for (int k = 0; k < 2; ++k) {
        const int slot = (cur + k) & 1;
        if (slot_pending[slot]) {
            check_cuda(cudaEventSynchronize(pool.events[slot]), what);
            parallel_host_memcpy_omp(dst_b + pending_off[slot], pool.slots[slot], pending_len[slot]);
        }
    }
}

inline uint32_t host_log2_pow2(uint32_t x) noexcept {
    uint32_t k = 0U;
    while ((1U << k) < x) ++k;
    return k;
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    T* get() const noexcept { return ptr; }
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

size_t cuda_pools_free_vram_bytes() noexcept {
    size_t free_b = 0ULL;
    size_t total_b = 0ULL;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0ULL;
    }
    return free_b;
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

    const size_t budget = std::max<size_t>(available_vram_budget(), block_bytes + D * sizeof(ExtField));
    DeviceBuf<ExtField> d_eqc(D, "w_fold1/eq_c");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold1/H2D eq_c");

    const size_t per_r_bytes = block_bytes + static_cast<size_t>(D) * sizeof(ExtField);
    const uint32_t r_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_r_bytes));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, r_step);
    DeviceBuf<uint8_t> d_w(static_cast<size_t>(r_alloc) * block_bytes, "w_fold1/w");
    DeviceBuf<ExtField> d_out(static_cast<size_t>(r_alloc) * D, "w_fold1/out");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        h2d_fast(d_w.get(), w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                 static_cast<size_t>(r_cnt) * block_bytes, "w_fold1/H2D w");
        const size_t total_rk = static_cast<size_t>(r_cnt) * D;
        const unsigned grid = static_cast<unsigned>((total_rk + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        auth_fold_w_packed_1axis_kernel<<<grid, kBlock>>>(d_w.get(), total_rk, D, d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "w_fold1/launch");
        d2h_fast(out_rd.data() + static_cast<size_t>(r0) * D, d_out.get(),
                 total_rk * sizeof(ExtField), "w_fold1/D2H out");
    }
}

void cuda_auth_fold_w_packed_1axis_pair(std::span<const uint8_t> w_packed,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_c0,
                                        std::span<const ExtField> eq_c1,
                                        std::span<ExtField> out_rd0,
                                        std::span<ExtField> out_rd1) {
    if (R_cap == 0U || D == 0U) return;
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * block_bytes);
    ARCHZKP_CHECK(eq_c0.size() == D && eq_c1.size() == D);
    ARCHZKP_CHECK(out_rd0.size() == static_cast<size_t>(R_cap) * D &&
                  out_rd1.size() == static_cast<size_t>(R_cap) * D);

    const size_t per_r_bytes = block_bytes + 2ULL * static_cast<size_t>(D) * sizeof(ExtField);
    const size_t budget = std::max<size_t>(available_vram_budget(), per_r_bytes);
    DeviceBuf<ExtField> d_eqc0(D, "w_fold1p/eq_c0");
    DeviceBuf<ExtField> d_eqc1(D, "w_fold1p/eq_c1");
    check_cuda(cudaMemcpy(d_eqc0.get(), eq_c0.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold1p/H2D eq_c0");
    check_cuda(cudaMemcpy(d_eqc1.get(), eq_c1.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold1p/H2D eq_c1");

    const uint32_t r_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_r_bytes));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, r_step);
    DeviceBuf<uint8_t> d_w(static_cast<size_t>(r_alloc) * block_bytes, "w_fold1p/w");
    DeviceBuf<ExtField> d_out0(static_cast<size_t>(r_alloc) * D, "w_fold1p/out0");
    DeviceBuf<ExtField> d_out1(static_cast<size_t>(r_alloc) * D, "w_fold1p/out1");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        h2d_fast(d_w.get(), w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                 static_cast<size_t>(r_cnt) * block_bytes, "w_fold1p/H2D w");
        const size_t total_rk = static_cast<size_t>(r_cnt) * D;
        const unsigned grid = static_cast<unsigned>((total_rk + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        auth_fold_w_packed_1axis_pair_kernel<<<grid, kBlock>>>(
            d_w.get(), total_rk, D, d_eqc0.get(), d_eqc1.get(), d_out0.get(), d_out1.get());
        check_cuda(cudaGetLastError(), "w_fold1p/launch");
        d2h_fast(out_rd0.data() + static_cast<size_t>(r0) * D, d_out0.get(),
                 total_rk * sizeof(ExtField), "w_fold1p/D2H out0");
        d2h_fast(out_rd1.data() + static_cast<size_t>(r0) * D, d_out1.get(),
                 total_rk * sizeof(ExtField), "w_fold1p/D2H out1");
    }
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

    DeviceBuf<ExtField> d_xb(x_bar.size(), "mm_dot/x_bar");
    DeviceBuf<ExtField> d_wb(w_bar.size(), "mm_dot/w_bar");
    DeviceBuf<uint32_t> d_sx(I_mm, "mm_dot/src_x");
    DeviceBuf<uint32_t> d_wid(I_mm, "mm_dot/wid");
    DeviceBuf<ExtField> d_out(I_mm, "mm_dot/out");

    h2d_fast(d_xb.get(), x_bar.data(), x_bar.size() * sizeof(ExtField), "mm_dot/H2D x_bar");
    h2d_fast(d_wb.get(), w_bar.data(), w_bar.size() * sizeof(ExtField), "mm_dot/H2D w_bar");
    h2d_fast(d_sx.get(), src_x.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t), "mm_dot/H2D src_x");
    h2d_fast(d_wid.get(), wid.data(), static_cast<size_t>(I_mm) * sizeof(uint32_t), "mm_dot/H2D wid");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    const unsigned grid = (I_mm + kWarpsPerBlock - 1U) / kWarpsPerBlock;
    gather_and_dot_mm_bars_kernel<<<grid, kBlock>>>(
        d_xb.get(), d_wb.get(), d_sx.get(), d_wid.get(), I_mm, D, d_out.get());
    check_cuda(cudaGetLastError(), "mm_dot/launch");
    d2h_fast(out_p_mm.data(), d_out.get(), static_cast<size_t>(I_mm) * sizeof(ExtField), "mm_dot/D2H out");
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

    const size_t budget = std::max<size_t>(available_vram_budget(), block_bytes + sizeof(ExtField));
    DeviceBuf<ExtField> d_eqk(D, "w_fold2/eq_k");
    DeviceBuf<ExtField> d_eqc(D, "w_fold2/eq_c");
    check_cuda(cudaMemcpy(d_eqk.get(), eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold2/H2D eq_k");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold2/H2D eq_c");

    const size_t per_r_bytes = block_bytes + sizeof(ExtField);
    const uint32_t r_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_r_bytes));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, r_step);
    DeviceBuf<uint8_t> d_w(static_cast<size_t>(r_alloc) * block_bytes, "w_fold2/w");
    DeviceBuf<ExtField> d_out(r_alloc, "w_fold2/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        h2d_fast(d_w.get(), w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                 static_cast<size_t>(r_cnt) * block_bytes, "w_fold2/H2D w");
        auth_fold_w_packed_2axis_kernel<<<r_cnt, kBlock>>>(
            d_w.get(), r_cnt, D, d_eqk.get(), d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "w_fold2/launch");
        d2h_fast(out_r.data() + r0, d_out.get(),
                 static_cast<size_t>(r_cnt) * sizeof(ExtField), "w_fold2/D2H out");
    }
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

    const size_t slice_bytes = bc * sizeof(IntT);
    const size_t budget = std::max<size_t>(available_vram_budget(), slice_bytes + sizeof(ExtField));
    DeviceBuf<ExtField> d_eqb(B, "fold_bc/eq_b");
    DeviceBuf<ExtField> d_eqc(C, "fold_bc/eq_c");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_bc/H2D eq_b");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_bc/H2D eq_c");

    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / (slice_bytes + sizeof(ExtField))));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<IntT> d_src(static_cast<size_t>(a_alloc) * bc, "fold_bc/src");
    DeviceBuf<ExtField> d_out(a_alloc, "fold_bc/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        h2d_fast(d_src.get(), src_abc.data() + static_cast<size_t>(a0) * bc,
                 static_cast<size_t>(a_cnt) * slice_bytes, "fold_bc/H2D src");
        auth_fold_int_bc_kernel<IntT><<<a_cnt, kBlock>>>(
            d_src.get(), a_cnt, B, C, d_eqb.get(), d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_bc/launch");
        d2h_fast(out_a.data() + a0, d_out.get(),
                 static_cast<size_t>(a_cnt) * sizeof(ExtField), "fold_bc/D2H out");
    }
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

void cuda_auth_fold_i32_b(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_ac) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
    ARCHZKP_CHECK(src_abc.size() == static_cast<size_t>(A) * bc);
    ARCHZKP_CHECK(eq_b.size() == B && out_ac.size() == static_cast<size_t>(A) * C);

    const size_t slice_bytes = bc * sizeof(int32_t);
    const size_t per_a_bytes = slice_bytes + static_cast<size_t>(C) * sizeof(ExtField);
    const size_t budget = std::max<size_t>(available_vram_budget(), per_a_bytes);
    DeviceBuf<ExtField> d_eqb(B, "fold_b/eq_b");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_b/H2D eq_b");

    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_a_bytes));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<int32_t> d_src(static_cast<size_t>(a_alloc) * bc, "fold_b/src");
    DeviceBuf<ExtField> d_out(static_cast<size_t>(a_alloc) * C, "fold_b/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        h2d_fast(d_src.get(), src_abc.data() + static_cast<size_t>(a0) * bc,
                 static_cast<size_t>(a_cnt) * slice_bytes, "fold_b/H2D src");
        const size_t total = static_cast<size_t>(a_cnt) * C;
        const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
        auth_fold_i32_b_kernel<<<grid, kBlock>>>(d_src.get(), a_cnt, B, C, d_eqb.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_b/launch");
        d2h_fast(out_ac.data() + static_cast<size_t>(a0) * C, d_out.get(),
                 total * sizeof(ExtField), "fold_b/D2H out");
    }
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

    const size_t row_bytes = static_cast<size_t>(C) * sizeof(IntT);
    const size_t per_ab_bytes = row_bytes + sizeof(ExtField);
    const size_t budget = std::max<size_t>(available_vram_budget(), per_ab_bytes);
    DeviceBuf<ExtField> d_eqc(C, "fold_c/eq_c");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_c/H2D eq_c");

    const size_t ab_step = std::max<size_t>(1ULL, budget / per_ab_bytes);
    const size_t ab_alloc = std::min<size_t>(ab_tot, ab_step);
    DeviceBuf<IntT> d_src(ab_alloc * C, "fold_c/src");
    DeviceBuf<ExtField> d_out(ab_alloc, "fold_c/out");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    for (size_t ab0 = 0ULL; ab0 < ab_tot; ab0 += ab_alloc) {
        const size_t cnt = std::min<size_t>(ab_alloc, ab_tot - ab0);
        h2d_fast(d_src.get(), src_abc.data() + ab0 * C, cnt * row_bytes, "fold_c/H2D src");
        const unsigned grid = static_cast<unsigned>((cnt + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
        auth_fold_int_c_kernel<IntT><<<grid, kBlock>>>(d_src.get(), cnt, C, d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_c/launch");
        d2h_fast(out_ab.data() + ab0, d_out.get(), cnt * sizeof(ExtField), "fold_c/D2H out");
    }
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

    const size_t row_bytes = static_cast<size_t>(B) * sizeof(ExtField);
    const size_t per_a_bytes = row_bytes + sizeof(ExtField);
    const size_t budget = std::max<size_t>(available_vram_budget(), per_a_bytes);
    DeviceBuf<ExtField> d_eqb(B, "fold_ext_b/eq_b");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_ext_b/H2D eq_b");

    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(budget / per_a_bytes));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<ExtField> d_src(static_cast<size_t>(a_alloc) * B, "fold_ext_b/src");
    DeviceBuf<ExtField> d_out(a_alloc, "fold_ext_b/out");

    constexpr unsigned kBlock = 256U;
    constexpr unsigned kWarpsPerBlock = kBlock / 32U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        h2d_fast(d_src.get(), src_ab.data() + static_cast<size_t>(a0) * B,
                 static_cast<size_t>(a_cnt) * row_bytes, "fold_ext_b/H2D src");
        const unsigned grid = (a_cnt + kWarpsPerBlock - 1U) / kWarpsPerBlock;
        auth_fold_ext_b_kernel<<<grid, kBlock>>>(d_src.get(), a_cnt, B, d_eqb.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_ext_b/launch");
        d2h_fast(out_a.data() + a0, d_out.get(),
                 static_cast<size_t>(a_cnt) * sizeof(ExtField), "fold_ext_b/D2H out");
    }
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
