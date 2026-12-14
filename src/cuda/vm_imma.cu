#include "archzkp/vm/vm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace archzkp {

namespace {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error (" << cudaGetErrorString(err) << ") at " << file << ":" << line << " in " << expr;
        throw std::runtime_error(oss.str());
    }
}

#define AZKP_CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

inline constexpr uint32_t LIN_ACC_SINK_BUCKETS = 1024U;
inline constexpr uint32_t NORM_GRP_SINK_BUCKETS = 256U;
inline constexpr uint32_t IDLE_SINK_BUCKETS = 4096U;

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { free(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& other) noexcept {
        if (this != &other) {
            free();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n == 0) return;
        AZKP_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        count = n;
    }

    void upload(const std::vector<T>& host) {
        if (host.empty()) {
            free();
            return;
        }
        if (count != host.size()) {
            alloc(host.size());
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload_raw(const T* host_ptr, size_t n) {
        if (n == 0) {
            free();
            return;
        }
        if (count != n) {
            alloc(n);
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void zero() {
        if (ptr && count > 0) {
            AZKP_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }

    void download(std::vector<T>& host, size_t n) const {
        host.resize(n);
        if (n > 0) {
            AZKP_CUDA_CHECK(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

// ============================================================================
// 1. Device-Side Public LUT Helpers (Bit-Identical to PublicLuts::instance())
// ============================================================================

__device__ __forceinline__ int32_t dev_lookup_silu(const int32_t* __restrict__ silu_lut, int32_t x) {
    if (x < -65536) return 0;
    if (x > 65535) return x;
    return silu_lut[x + 65536];
}

__device__ __forceinline__ int32_t dev_lookup_exp18(const int32_t* __restrict__ exp18_lut, int64_t u_diff) {
    const uint32_t b_big = (u_diff >= 65536LL) ? 1U : 0U;
    const uint32_t u_idx = b_big ? 0U : static_cast<uint32_t>(u_diff);
    const int32_t raw = exp18_lut[u_idx];
    return b_big ? 0 : raw;
}

// ============================================================================
// 2. H100 sm_90a (and sm_80+) 3x3 Mixed u8/s8 PTX IMMA Primitives
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void mma_m16n8k32_u8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_s8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void run_imma_a_plane_3x3(
    const uint8_t sX[4][16][36],
    const uint8_t sW0[4][16][36],
    const uint8_t sW1[4][16][36],
    const uint8_t sW2[4][16][36],
    uint32_t warp_id,
    uint32_t g_id,
    uint32_t t_grp,
    int a_shift,
    bool a_signed,
    int64_t acc64[2][4]) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[warp_id][g_id][t_grp * 4U]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[warp_id][g_id + 8U][t_grp * 4U]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[warp_id][g_id][16U + t_grp * 4U]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[warp_id][g_id + 8U][16U + t_grp * 4U]);

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t cb = sl * 8U + g_id;
        int32_t d0, d1, d2, d3;

        // b_plane = 0 (u8)
        {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW0[warp_id][cb][t_grp * 4U]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW0[warp_id][cb][16U + t_grp * 4U]);
            if (a_signed) mma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            else          mma_m16n8k32_u8_u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            acc64[sl][0] += static_cast<int64_t>(d0) << a_shift;
            acc64[sl][1] += static_cast<int64_t>(d1) << a_shift;
            acc64[sl][2] += static_cast<int64_t>(d2) << a_shift;
            acc64[sl][3] += static_cast<int64_t>(d3) << a_shift;
        }
        // b_plane = 1 (u8)
        {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW1[warp_id][cb][t_grp * 4U]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW1[warp_id][cb][16U + t_grp * 4U]);
            if (a_signed) mma_m16n8k32_s8_u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            else          mma_m16n8k32_u8_u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            acc64[sl][0] += static_cast<int64_t>(d0) << (a_shift + 8);
            acc64[sl][1] += static_cast<int64_t>(d1) << (a_shift + 8);
            acc64[sl][2] += static_cast<int64_t>(d2) << (a_shift + 8);
            acc64[sl][3] += static_cast<int64_t>(d3) << (a_shift + 8);
        }
        // b_plane = 2 (s8)
        {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW2[warp_id][cb][t_grp * 4U]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW2[warp_id][cb][16U + t_grp * 4U]);
            if (a_signed) mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            else          mma_m16n8k32_u8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            acc64[sl][0] += static_cast<int64_t>(d0) << (a_shift + 16);
            acc64[sl][1] += static_cast<int64_t>(d1) << (a_shift + 16);
            acc64[sl][2] += static_cast<int64_t>(d2) << (a_shift + 16);
            acc64[sl][3] += static_cast<int64_t>(d3) << (a_shift + 16);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Standalone 3x3 mixed u8/s8 PTX IMMA GEMM kernel for arbitrary (M, N, K):
// C_i64[M, N] = A_int24[M, K] * B_int20_packed3[K, N] (exact int64 accumulation).
// Grid: (ceil(N/8), min(ceil(M/16), 65535)), Block: 32 threads (grid-strided on M).
__global__ void kernel_imma_gemm_3x3_test(
    const int32_t* __restrict__ A,         // (M, K)
    const uint8_t* __restrict__ B_packed,  // (K, N, 3)
    int64_t* __restrict__ C_out,           // (M, N)
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 8U;
    if (tile_n >= N) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ uint8_t sA0[16][36];
    alignas(16) __shared__ uint8_t sA1[16][36];
    alignas(16) __shared__ uint8_t sA2[16][36];
    alignas(16) __shared__ uint8_t sB0[8][36];
    alignas(16) __shared__ uint8_t sB1[8][36];
    alignas(16) __shared__ uint8_t sB2[8][36];

    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        int64_t acc64[4] = {0LL, 0LL, 0LL, 0LL};

        for (uint32_t k0 = 0U; k0 < K; k0 += 32U) {
            for (uint32_t idx = lane; idx < 16U * 32U; idx += 32U) {
                const uint32_t r = idx >> 5U;
                const uint32_t k = idx & 31U;
                const uint32_t gr = tile_m + r;
                const uint32_t gk = k0 + k;
                const uint32_t ux = (gr < M && gk < K) ? static_cast<uint32_t>(A[static_cast<size_t>(gr) * K + gk]) : 0U;
                sA0[r][k] = static_cast<uint8_t>(ux & 0xFFU);
                sA1[r][k] = static_cast<uint8_t>((ux >> 8U) & 0xFFU);
                sA2[r][k] = static_cast<uint8_t>((ux >> 16U) & 0xFFU);
            }
            for (uint32_t idx = lane; idx < 32U * 8U; idx += 32U) {
                const uint32_t k = idx >> 3U;
                const uint32_t n = idx & 7U;
                const uint32_t gk = k0 + k;
                const uint32_t gn = tile_n + n;
                if (gk < K && gn < N) {
                    const uint8_t* bp = B_packed + (static_cast<size_t>(gk) * N + gn) * 3ULL;
                    sB0[n][k] = bp[0];
                    sB1[n][k] = bp[1];
                    sB2[n][k] = bp[2];
                } else {
                    sB0[n][k] = 0U;
                    sB1[n][k] = 0U;
                    sB2[n][k] = 0U;
                }
            }
            __syncwarp();

            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sA0[g_id][t_grp * 4U]);
            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sA0[g_id + 8U][t_grp * 4U]);
            const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sA0[g_id][16U + t_grp * 4U]);
            const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sA0[g_id + 8U][16U + t_grp * 4U]);

            const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sA1[g_id][t_grp * 4U]);
            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sA1[g_id + 8U][t_grp * 4U]);
            const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sA1[g_id][16U + t_grp * 4U]);
            const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sA1[g_id + 8U][16U + t_grp * 4U]);

            const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&sA2[g_id][t_grp * 4U]);
            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&sA2[g_id + 8U][t_grp * 4U]);
            const uint32_t a2_2 = *reinterpret_cast<const uint32_t*>(&sA2[g_id][16U + t_grp * 4U]);
            const uint32_t a2_3 = *reinterpret_cast<const uint32_t*>(&sA2[g_id + 8U][16U + t_grp * 4U]);

            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sB0[g_id][t_grp * 4U]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sB0[g_id][16U + t_grp * 4U]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sB1[g_id][t_grp * 4U]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sB1[g_id][16U + t_grp * 4U]);
            const uint32_t b2_0 = *reinterpret_cast<const uint32_t*>(&sB2[g_id][t_grp * 4U]);
            const uint32_t b2_1 = *reinterpret_cast<const uint32_t*>(&sB2[g_id][16U + t_grp * 4U]);

            int32_t p00[4], p01[4], p02[4], p10[4], p11[4], p12[4], p20[4], p21[4], p22[4];
            mma_m16n8k32_u8_u8(p00[0], p00[1], p00[2], p00[3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, 0, 0, 0, 0);
            mma_m16n8k32_u8_u8(p01[0], p01[1], p01[2], p01[3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, 0, 0, 0, 0);
            mma_m16n8k32_u8_s8(p02[0], p02[1], p02[2], p02[3], a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, 0, 0, 0, 0);

            mma_m16n8k32_u8_u8(p10[0], p10[1], p10[2], p10[3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, 0, 0, 0, 0);
            mma_m16n8k32_u8_u8(p11[0], p11[1], p11[2], p11[3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, 0, 0, 0, 0);
            mma_m16n8k32_u8_s8(p12[0], p12[1], p12[2], p12[3], a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, 0, 0, 0, 0);

            mma_m16n8k32_s8_u8(p20[0], p20[1], p20[2], p20[3], a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, 0, 0, 0, 0);
            mma_m16n8k32_s8_u8(p21[0], p21[1], p21[2], p21[3], a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, 0, 0, 0, 0);
            mma_m16n8k32_s8_s8(p22[0], p22[1], p22[2], p22[3], a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, 0, 0, 0, 0);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc64[i] += static_cast<int64_t>(p00[i])
                          + ((static_cast<int64_t>(p01[i]) + static_cast<int64_t>(p10[i])) << 8)
                          + ((static_cast<int64_t>(p02[i]) + static_cast<int64_t>(p11[i]) + static_cast<int64_t>(p20[i])) << 16)
                          + ((static_cast<int64_t>(p12[i]) + static_cast<int64_t>(p21[i])) << 24)
                          + (static_cast<int64_t>(p22[i]) << 32);
            }
            __syncwarp();
        }

        const uint32_t r0 = tile_m + g_id;
        const uint32_t r1 = tile_m + g_id + 8U;
        const uint32_t c0 = tile_n + t_grp * 2U;
        const uint32_t c1 = c0 + 1U;
        if (r0 < M && c0 < N) C_out[static_cast<size_t>(r0) * N + c0] = acc64[0];
        if (r0 < M && c1 < N) C_out[static_cast<size_t>(r0) * N + c1] = acc64[1];
        if (r1 < M && c0 < N) C_out[static_cast<size_t>(r1) * N + c0] = acc64[2];
        if (r1 < M && c1 < N) C_out[static_cast<size_t>(r1) * N + c1] = acc64[3];
    }
#else
    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        for (uint32_t idx = lane; idx < 16U * 8U; idx += 32U) {
            const uint32_t r = tile_m + (idx >> 3U);
            const uint32_t c = tile_n + (idx & 7U);
            if (r < M && c < N) {
                int64_t acc = 0LL;
                for (uint32_t k = 0U; k < K; ++k) {
                    const int64_t xv = static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]);
                    const int64_t wv = static_cast<int64_t>(unpack_i24_3bytes(
                        B_packed + (static_cast<size_t>(k) * N + c) * 3ULL));
                    acc += xv * wv;
                }
                C_out[static_cast<size_t>(r) * N + c] = acc;
            }
        }
    }
#endif
}

// ============================================================================
// 3. Wave Execution Kernels (Grid axis X = t <= 262144, axis Y = slots <= 32768)
// ============================================================================

__global__ void kernel_wave_embed(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ dst_emb,
    const uint32_t* __restrict__ emb_base,
    const uint8_t*  __restrict__ W_packed,
    const uint32_t* __restrict__ tok_ids,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const uint32_t tid = tok_ids[t];
    const uint32_t q_tok = tid / D;
    const uint32_t r_tok = tid % D;
    const uint32_t wid_e = emb_base[u] + q_tok;
    const size_t w_off = (static_cast<size_t>(wid_e) * D * D + static_cast<size_t>(r_tok) * D + c) * 3ULL;
    const int32_t val = unpack_i24_3bytes(W_packed + w_off);
    X[(static_cast<size_t>(dst_emb[u]) * stride_T + t) * D + c] = val;
}

// Wave Linear: Exact Scalar Int64 CUDA Kernel (Grid: (t_count, num_slots), Block: D)
__global__ void kernel_wave_linear_scalar(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    __shared__ int32_t s_x[128];
    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];

    int64_t acc = 0LL;
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t sx = lin_mm_src_x[p];
        s_x[c] = X[(static_cast<size_t>(sx) * stride_T + t) * D + c];
        __syncthreads();

        const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D * D * 3ULL;
        for (uint32_t k = 0U; k < D; ++k) {
            const int64_t xk = static_cast<int64_t>(s_x[k]);
            const int64_t wv = static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D + c) * 3ULL));
            acc += xk * wv;
        }
        __syncthreads();
    }

    const int32_t q = sat_round_shift12(acc);
    const int32_t bv = beta[static_cast<size_t>(u) * D + c];
    const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D + c];
    const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                      static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
    const int32_t out_val = static_cast<int32_t>(clamp_int24(z));
    if (idle_sink_opt != nullptr) {
        const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
        atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D + c], static_cast<unsigned int>(out_val));
    } else {
        X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D + c] = out_val;
    }
}

// Wave Linear: H100 sm_90a 3x3 Mixed u8/s8 PTX IMMA Tensor Core Kernel (Zero-Spill Split-K)
// Grid: (num_slots * col_tiles <= 262144, ceil(t_count / 16) <= 16384), Block: 128 threads (4 warps)
__global__ void kernel_wave_linear_imma(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt) {
    const uint32_t col_tiles = (D == 128U) ? 8U : 1U;
    const uint32_t s_idx = blockIdx.x / col_tiles;
    const uint32_t col_tile = blockIdx.x - s_idx * col_tiles;
    const uint32_t t_tile = blockIdx.y * 16U;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t rows_active = (t_count - t_tile < 16U) ? (t_count - t_tile) : 16U;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t warp_id = tid >> 5U;  // 0..3 -> owns k0 = warp_id * 32
    const uint32_t lane = tid & 31U;     // 0..31
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3
    const uint32_t k0 = warp_id * 32U;

    alignas(16) __shared__ uint8_t sX0[4][16][36];
    alignas(16) __shared__ uint8_t sX1[4][16][36];
    alignas(16) __shared__ uint8_t sX2[4][16][36];
    alignas(16) __shared__ uint8_t sW0[4][16][36];
    alignas(16) __shared__ uint8_t sW1[4][16][36];
    alignas(16) __shared__ uint8_t sW2[4][16][36];
    alignas(16) __shared__ uint8_t sRaw[4][32][48];
    alignas(16) __shared__ int64_t sRed[4][16][16];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};

    if (k0 < D) {
        for (uint32_t r = rows_active; r < 16U; ++r) {
            sX0[warp_id][r][lane] = 0U;
            sX1[warp_id][r][lane] = 0U;
            sX2[warp_id][r][lane] = 0U;
        }
        if (D < 32U && lane >= D) {
            for (uint32_t c = 0U; c < 16U; ++c) {
                sW0[warp_id][c][lane] = 0U;
                sW1[warp_id][c][lane] = 0U;
                sW2[warp_id][c][lane] = 0U;
            }
        }

        const uint32_t k_valid = (D - k0 < 32U) ? (D - k0) : 32U;
        const uint32_t n_u32_words = k_valid * 12U;

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t sx = lin_mm_src_x[p];
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D * D * 3ULL;

            const uint32_t gk_x = k0 + lane;
            for (uint32_t r = 0U; r < rows_active; ++r) {
                const uint32_t ux = (gk_x < D)
                                        ? static_cast<uint32_t>(
                                              X[(static_cast<size_t>(sx) * stride_T + (t_start + t_tile + r)) * D + gk_x])
                                        : 0U;
                sX0[warp_id][r][lane] = static_cast<uint8_t>(ux & 0xFFU);
                sX1[warp_id][r][lane] = static_cast<uint8_t>((ux >> 8U) & 0xFFU);
                sX2[warp_id][r][lane] = static_cast<uint8_t>((ux >> 16U) & 0xFFU);
            }

            for (uint32_t wi = lane; wi < n_u32_words; wi += 32U) {
                const uint32_t kr = wi / 12U;
                const uint32_t word_in_row = wi - kr * 12U;
                const uint8_t* src_row = w_tile + (static_cast<size_t>(k0 + kr) * D + c_base) * 3ULL;
                const uint32_t val = *reinterpret_cast<const uint32_t*>(src_row + word_in_row * 4U);
                *reinterpret_cast<uint32_t*>(&sRaw[warp_id][kr][word_in_row * 4U]) = val;
            }
            __syncwarp();

            if (lane < k_valid) {
                const uint8_t* rp = &sRaw[warp_id][lane][0];
                #pragma unroll
                for (uint32_t c = 0U; c < 16U; ++c) {
                    sW0[warp_id][c][lane] = rp[c * 3U];
                    sW1[warp_id][c][lane] = rp[c * 3U + 1U];
                    sW2[warp_id][c][lane] = rp[c * 3U + 2U];
                }
            }
            __syncwarp();

            run_imma_a_plane_3x3(sX0, sW0, sW1, sW2, warp_id, g_id, t_grp, 0, false, acc64);
            run_imma_a_plane_3x3(sX1, sW0, sW1, sW2, warp_id, g_id, t_grp, 8, false, acc64);
            run_imma_a_plane_3x3(sX2, sW0, sW1, sW2, warp_id, g_id, t_grp, 16, true, acc64);
            __syncwarp();
        }
    }

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t c0 = sl * 8U + t_grp * 2U;
        sRed[warp_id][g_id][c0]           = acc64[sl][0];
        sRed[warp_id][g_id][c0 + 1U]      = acc64[sl][1];
        sRed[warp_id][g_id + 8U][c0]      = acc64[sl][2];
        sRed[warp_id][g_id + 8U][c0 + 1U] = acc64[sl][3];
    }
    __syncthreads();

    const uint32_t d_drawer = dst_lin[u];
    const uint32_t r_en = res_en[u];
    const uint32_t s_res = src_res[u];
    const int32_t* beta_u = beta + static_cast<size_t>(u) * D;

    const uint32_t total_out = rows_active * 16U;
    for (uint32_t idx = tid; idx < total_out; idx += 128U) {
        const uint32_t r = idx >> 4U;
        const uint32_t c_loc = idx & 15U;
        const uint32_t cc = c_base + c_loc;
        const uint32_t t = t_start + t_tile + r;
        const int64_t total_acc = sRed[0][r][c_loc] + sRed[1][r][c_loc] + sRed[2][r][c_loc] + sRed[3][r][c_loc];
        const int32_t q = sat_round_shift12(total_acc);
        const int32_t bv = beta_u[cc];
        const int32_t rv = X[(static_cast<size_t>(s_res) * stride_T + t) * D + cc];
        const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                          static_cast<int64_t>(r_en) * static_cast<int64_t>(rv);
        const int32_t out_val = static_cast<int32_t>(clamp_int24(z));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x + r) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D + cc], static_cast<unsigned int>(out_val));
        } else {
            X[(static_cast<size_t>(d_drawer) * stride_T + t) * D + cc] = out_val;
        }
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t = t_start + t_tile + r;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < 16U) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t sx = lin_mm_src_x[p];
                const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D * D * 3ULL;
                for (uint32_t k = 0U; k < D; ++k) {
                    const int64_t xk = static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t) * D + k]);
                    const int64_t wv = static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D + cc) * 3ULL));
                    acc += xk * wv;
                }
            }
            const int32_t q = sat_round_shift12(acc);
            const int32_t bv = beta[static_cast<size_t>(u) * D + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D + cc];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            const int32_t out_val = static_cast<int32_t>(clamp_int24(z));
            if (idle_sink_opt != nullptr) {
                const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x + r) & (IDLE_SINK_BUCKETS - 1U);
                atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D + cc], static_cast<unsigned int>(out_val));
            } else {
                X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D + cc] = out_val;
            }
        }
    }
#endif
}

__global__ void kernel_wave_rmsnorm(
    const uint32_t* __restrict__ norm_groups,
    uint32_t num_groups,
    const uint32_t* __restrict__ norm_grp_offsets,
    const uint32_t* __restrict__ norm_grp_slots,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ dst_norm,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ gamma,
    const uint64_t* __restrict__ eps_scaled,
    const uint64_t* __restrict__ num_scale,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t g_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (g_idx >= num_groups || t_rel >= t_count || c >= D) return;

    __shared__ uint64_t s_sum[128];
    __shared__ uint64_t s_rinv;

    const uint32_t g = norm_groups[g_idx];
    const uint32_t t = t_start + t_rel;
    const uint32_t p0 = norm_grp_offsets[g];
    const uint32_t p1 = norm_grp_offsets[g + 1U];

    uint64_t local_sq = 0ULL;
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t su = norm_grp_slots[p];
        const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
        const int64_t v = vc ? static_cast<int64_t>(X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c]) : 0LL;
        local_sq += static_cast<uint64_t>(v * v);
    }
    s_sum[c] = local_sq;
    __syncthreads();

    for (uint32_t stride = D >> 1U; stride > 0U; stride >>= 1U) {
        if (c < stride) {
            s_sum[c] += s_sum[c + stride];
        }
        __syncthreads();
    }
    if (c == 0U) {
        const uint64_t sq_total = eps_scaled[g] + s_sum[0];
        const uint64_t sigma = isqrt_u64(sq_total);
        const uint64_t h_half = sigma >> 1ULL;
        s_rinv = (num_scale[g] + h_half) / sigma;
    }
    __syncthreads();

    const int64_t r_inv_g = static_cast<int64_t>(s_rinv);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t su = norm_grp_slots[p];
        const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
        const int64_t u_eff = vc ? static_cast<int64_t>(X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c]) : 0LL;
        const int32_t n_mid = sat_round_shift12(u_eff * r_inv_g);
        const int32_t y_out = sat_round_shift12(static_cast<int64_t>(n_mid) * static_cast<int64_t>(gamma[static_cast<size_t>(su) * D + c]));
        X[(static_cast<size_t>(dst_norm[su]) * stride_T + t) * D + c] = y_out;
    }
}

__global__ void kernel_wave_rope(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ dst_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ Omega,
    const int32_t*  __restrict__ cos_lut,
    const int32_t*  __restrict__ sin_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t m_i = threadIdx.x;
    const uint32_t half = D >> 1U;
    if (s_idx >= num_slots || t_rel >= t_count || m_i >= half) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const uint64_t phase = static_cast<uint64_t>(t) * static_cast<uint64_t>(Omega[static_cast<size_t>(u) * half + m_i]);
    const uint32_t phi = static_cast<uint32_t>((phase >> 16ULL) & 0xFFFFULL);
    const int64_t amp = static_cast<int64_t>(rope_amp[u]);
    const int32_t c_rot = sat_round_shift12(static_cast<int64_t>(cos_lut[phi]) * amp);
    const int32_t s_rot = sat_round_shift12(static_cast<int64_t>(sin_lut[phi]) * amp);

    const size_t src_off = (static_cast<size_t>(src_rope[u]) * stride_T + t) * D + 2U * m_i;
    const size_t dst_off = (static_cast<size_t>(dst_rope[u]) * stride_T + t) * D + 2U * m_i;
    const int64_t ue = static_cast<int64_t>(X[src_off]);
    const int64_t uo = static_cast<int64_t>(X[src_off + 1U]);
    X[dst_off]      = sat_round_shift12(ue * c_rot - uo * s_rot);
    X[dst_off + 1U] = sat_round_shift12(ue * s_rot + uo * c_rot);
}

__global__ void kernel_wave_swiglu(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const uint32_t* __restrict__ dst_swiglu,
    const int32_t*  __restrict__ silu_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const int32_t ug = X[(static_cast<size_t>(src_gate[u]) * stride_T + t) * D + c];
    const int32_t vu = X[(static_cast<size_t>(src_up[u]) * stride_T + t) * D + c];
    const int32_t ss = dev_lookup_silu(silu_lut, ug);
    X[(static_cast<size_t>(dst_swiglu[u]) * stride_T + t) * D + c] =
        sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(vu));
}

// Wave Attention: exact Q12.12 causal SWA attention (Grid: (t_count, num_slots), Block: D)
// Unconditionally sweeps ALL 0 <= j <= t in both passes with branchless W_swa masking so loop bounds
// and memory access patterns are 100% oblivious to private W_swa[h] in both serving and witness modes.
__global__ void kernel_wave_attn(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ dst_O,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    bool full_causal_const_time,
    int32_t* __restrict__ X) {
    (void)full_causal_const_time;
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    __shared__ int32_t s_qhat[128];
    __shared__ int64_t s_red[128];
    __shared__ int64_t s_mmax;

    const uint32_t h = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * stride_T + t) * D + c];
    s_qhat[c] = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    __syncthreads();

    const uint32_t w_swa = W_swa[h];
    const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * stride_T * D;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * stride_T * D;

    int64_t local_max = INT64_MIN;
    for (uint32_t j = 0U; j <= t; ++j) {
        s_red[c] = static_cast<int64_t>(s_qhat[c]) * static_cast<int64_t>(k_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
        for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
            if (c < st) s_red[c] += s_red[c + st];
            __syncthreads();
        }
        if (c == 0U) {
            const int64_t sc = (s_red[0] + Q12_HALF) >> Q12_SHIFT;
            const bool in_win = (j >= j_win_start);
            local_max = (in_win && sc > local_max) ? sc : local_max;
        }
        __syncthreads();
    }
    if (c == 0U) s_mmax = local_max;
    __syncthreads();

    const int64_t m_max = s_mmax;

    int64_t z_sum = 0LL;
    int64_t acc_c = 0LL;
    for (uint32_t j = 0U; j <= t; ++j) {
        s_red[c] = static_cast<int64_t>(s_qhat[c]) * static_cast<int64_t>(k_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
        for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
            if (c < st) s_red[c] += s_red[c + st];
            __syncthreads();
        }
        const int64_t sc = (s_red[0] + Q12_HALF) >> Q12_SHIFT;
        const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
        const int64_t u_diff = in_win * (m_max - sc);
        const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
        z_sum += ew;
        acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
    }

    const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
    const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
    const uint64_t o_tilde = num / denom;
    X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * D + c] =
        static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
}

// Constant-work idle Attention complement for G8 closure in run_batch_witness
// Executes exact same full-causal work as kernel_wave_attn for (B_attn - active_attn) idle heads,
// accumulating epilogue output via race-free atomicAdd into dedicated 2 MiB d_idle_sink (never touches d_X).
__global__ void kernel_idle_attn_complement(
    uint32_t num_idle_heads,
    uint32_t T,
    uint32_t D,
    const int32_t* __restrict__ exp18_lut,
    const int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink) {
    const uint32_t t = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (h_idx >= num_idle_heads || t >= T || c >= D) return;

    __shared__ int32_t s_qhat[128];
    __shared__ int64_t s_red[128];
    __shared__ int64_t s_mmax;

    s_qhat[c] = X[(static_cast<size_t>(0U) * T + t) * D + c];
    __syncthreads();

    const int32_t* k_base = X;  // drawer 0 (all zeros)
    const int32_t* v_base = X;

    int64_t local_max = INT64_MIN;
    for (uint32_t j = 0U; j <= t; ++j) {
        s_red[c] = static_cast<int64_t>(s_qhat[c]) * static_cast<int64_t>(k_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
        for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
            if (c < st) s_red[c] += s_red[c + st];
            __syncthreads();
        }
        if (c == 0U) {
            const int64_t sc = (s_red[0] + Q12_HALF) >> Q12_SHIFT;
            if (sc > local_max) local_max = sc;
        }
        __syncthreads();
    }
    if (c == 0U) s_mmax = local_max;
    __syncthreads();
    const int64_t m_max = s_mmax;

    int64_t z_sum = 0LL;
    int64_t acc_c = 0LL;
    for (uint32_t j = 0U; j <= t; ++j) {
        s_red[c] = static_cast<int64_t>(s_qhat[c]) * static_cast<int64_t>(k_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
        for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
            if (c < st) s_red[c] += s_red[c + st];
            __syncthreads();
        }
        const int64_t sc = (s_red[0] + Q12_HALF) >> Q12_SHIFT;
        const int64_t ew = static_cast<int64_t>(dev_lookup_exp18(exp18_lut, m_max - sc));
        z_sum += ew;
        acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
    }
    const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
    const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
    const uint64_t o_tilde = num / denom;
    const int32_t out_val = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
    const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
    atomicAdd(&idle_sink[static_cast<size_t>(bucket) * D + c], static_cast<unsigned int>(out_val));
}

// Gather logits for a single row t into flat V_pad array
__global__ void kernel_gather_logits_row(
    const int32_t* __restrict__ X,
    uint32_t s_logit_base,
    uint32_t B_V,
    uint32_t t,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ out_logits) {
    const uint32_t b = blockIdx.x;
    const uint32_t c = threadIdx.x;
    if (b >= B_V || c >= D) return;
    out_logits[static_cast<size_t>(b) * D + c] =
        X[(static_cast<size_t>(s_logit_base + b) * stride_T + t) * D + c];
}

// GPU argmax over V_pad with exact smallest-index tie-breaking
__global__ void kernel_greedy_argmax(
    const int32_t* __restrict__ logits,
    const uint8_t* __restrict__ valid_vocab,
    uint32_t V_pad,
    uint32_t* __restrict__ out_win_id) {
    __shared__ int64_t s_val[256];
    __shared__ uint32_t s_id[256];
    const uint32_t tid = threadIdx.x;

    int64_t best_v = INT64_MIN;
    uint32_t best_i = V_pad;
    for (uint32_t v = tid; v < V_pad; v += 256U) {
        if (valid_vocab[v] == 1U) {
            const int64_t sc = static_cast<int64_t>(logits[v]);
            if (best_i == V_pad || sc > best_v || (sc == best_v && v < best_i)) {
                best_v = sc;
                best_i = v;
            }
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();

    for (uint32_t st = 128U; st > 0U; st >>= 1U) {
        if (tid < st) {
            const uint32_t oi = s_id[tid + st];
            const int64_t ov = s_val[tid + st];
            if (oi < V_pad) {
                if (s_id[tid] == V_pad || ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                    s_val[tid] = ov;
                    s_id[tid] = oi;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out_win_id[0] = s_id[0];
    }
}

// ============================================================================
// 4. Branchless Full-Container Constant-Work Dense Witness Kernels (G8 Closure)
// ============================================================================

__global__ void kernel_dense_embed_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_emb_max,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ is_real_emb,
    const uint32_t* __restrict__ emb_base,
    const uint8_t*  __restrict__ W_packed,
    const uint32_t* __restrict__ q_tok,
    const uint32_t* __restrict__ r_tok,
    uint32_t* __restrict__ wid_emb,
    int32_t*  __restrict__ Y_emb) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_emb_max || t >= T || c >= D) return;

    const uint32_t we = emb_base[u] + is_real_emb[u] * q_tok[t];
    if (c == 0U) {
        wid_emb[static_cast<size_t>(u_loc) * T + t] = we;
    }
    const size_t w_off = (static_cast<size_t>(we) * D * D + static_cast<size_t>(r_tok[t]) * D + c) * 3ULL;
    Y_emb[(static_cast<size_t>(u_loc) * T + t) * D + c] = unpack_i24_3bytes(W_packed + w_off);
}

// Constant-Work Full-Container LinearPool Micro-Op Scatter (H100 3x3 PTX IMMA)
// Executes unconditionally over ALL I_mm micro-ops (both is_real_mm == 0 and 1) on time tile [t_offset, t_offset + t_count).
// For idle micro-ops (is_real_mm[i] == 0): reads distinct HBM tile W[i % R_cap] against X[0] == 0
// (eliminating L2 cache-hit timing shortcuts on W[0]) and scatters 0 into spread sink buckets
// Acc_lin[N_lin + (i & (LIN_ACC_SINK_BUCKETS - 1))] (eliminating atomic contention on slot 0).
// Grid: (I_mm * col_tiles <= 4194304, ceil(t_count / 16) <= 16384), Block: 128 threads (4 warps)
__global__ void kernel_dense_mm_scatter_imma(
    uint32_t I_mm,
    uint32_t N_lin,
    uint32_t R_cap,
    uint32_t T,
    uint32_t t_offset,
    uint32_t t_count,
    uint32_t D,
    const uint32_t* __restrict__ is_real_mm,
    const uint32_t* __restrict__ src_X,
    const uint32_t* __restrict__ acc_slot,
    const uint32_t* __restrict__ wid,
    const uint8_t*  __restrict__ W_packed,
    const int32_t*  __restrict__ X,
    int64_t* __restrict__ Acc_lin_ext) {
    const uint32_t col_tiles = (D == 128U) ? 8U : 1U;
    const uint32_t i = blockIdx.x / col_tiles;
    const uint32_t col_tile = blockIdx.x - i * col_tiles;
    const uint32_t t_loc_tile = blockIdx.y * 16U;
    if (i >= I_mm || t_loc_tile >= t_count) return;

    const uint32_t c_base = col_tile * 16U;
    const uint32_t rows_active = (t_count - t_loc_tile < 16U) ? (t_count - t_loc_tile) : 16U;
    const uint32_t real_m = is_real_mm[i];
    const uint32_t sx = src_X[i];  // 0 on idle micro-ops (X[0] == 0)
    const uint32_t wid_eff = real_m ? wid[i] : (i % R_cap);
    const uint32_t dst_slot = real_m ? acc_slot[i] : (N_lin + (i & (LIN_ACC_SINK_BUCKETS - 1U)));
    const uint8_t* w_tile = W_packed + static_cast<size_t>(wid_eff) * D * D * 3ULL;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t k0 = warp_id * 32U;

    alignas(16) __shared__ uint8_t sX0[4][16][36];
    alignas(16) __shared__ uint8_t sX1[4][16][36];
    alignas(16) __shared__ uint8_t sX2[4][16][36];
    alignas(16) __shared__ uint8_t sW0[4][16][36];
    alignas(16) __shared__ uint8_t sW1[4][16][36];
    alignas(16) __shared__ uint8_t sW2[4][16][36];
    alignas(16) __shared__ uint8_t sRaw[4][32][48];
    alignas(16) __shared__ int64_t sRed[4][16][16];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};

    if (k0 < D) {
        const uint32_t gk_x = k0 + lane;
        for (uint32_t r = 0U; r < rows_active; ++r) {
            const uint32_t ux = (gk_x < D)
                                    ? static_cast<uint32_t>(
                                          X[(static_cast<size_t>(sx) * T + (t_offset + t_loc_tile + r)) * D + gk_x])
                                    : 0U;
            sX0[warp_id][r][lane] = static_cast<uint8_t>(ux & 0xFFU);
            sX1[warp_id][r][lane] = static_cast<uint8_t>((ux >> 8U) & 0xFFU);
            sX2[warp_id][r][lane] = static_cast<uint8_t>((ux >> 16U) & 0xFFU);
        }
        for (uint32_t r = rows_active; r < 16U; ++r) {
            sX0[warp_id][r][lane] = 0U;
            sX1[warp_id][r][lane] = 0U;
            sX2[warp_id][r][lane] = 0U;
        }
        if (D < 32U && lane >= D) {
            for (uint32_t c = 0U; c < 16U; ++c) {
                sW0[warp_id][c][lane] = 0U;
                sW1[warp_id][c][lane] = 0U;
                sW2[warp_id][c][lane] = 0U;
            }
        }

        const uint32_t k_valid = (D - k0 < 32U) ? (D - k0) : 32U;
        const uint32_t n_u32_words = k_valid * 12U;
        for (uint32_t wi = lane; wi < n_u32_words; wi += 32U) {
            const uint32_t kr = wi / 12U;
            const uint32_t word_in_row = wi - kr * 12U;
            const uint8_t* src_row = w_tile + (static_cast<size_t>(k0 + kr) * D + c_base) * 3ULL;
            const uint32_t val = *reinterpret_cast<const uint32_t*>(src_row + word_in_row * 4U);
            *reinterpret_cast<uint32_t*>(&sRaw[warp_id][kr][word_in_row * 4U]) = val;
        }
        __syncwarp();

        if (lane < k_valid) {
            const uint8_t* rp = &sRaw[warp_id][lane][0];
            #pragma unroll
            for (uint32_t c = 0U; c < 16U; ++c) {
                sW0[warp_id][c][lane] = rp[c * 3U];
                sW1[warp_id][c][lane] = rp[c * 3U + 1U];
                sW2[warp_id][c][lane] = rp[c * 3U + 2U];
            }
        }
        __syncwarp();

        run_imma_a_plane_3x3(sX0, sW0, sW1, sW2, warp_id, g_id, t_grp, 0, false, acc64);
        run_imma_a_plane_3x3(sX1, sW0, sW1, sW2, warp_id, g_id, t_grp, 8, false, acc64);
        run_imma_a_plane_3x3(sX2, sW0, sW1, sW2, warp_id, g_id, t_grp, 16, true, acc64);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t c0 = sl * 8U + t_grp * 2U;
        sRed[warp_id][g_id][c0]           = acc64[sl][0];
        sRed[warp_id][g_id][c0 + 1U]      = acc64[sl][1];
        sRed[warp_id][g_id + 8U][c0]      = acc64[sl][2];
        sRed[warp_id][g_id + 8U][c0 + 1U] = acc64[sl][3];
    }
    __syncthreads();

    const uint32_t total_out = rows_active * 16U;
    for (uint32_t idx = tid; idx < total_out; idx += 128U) {
        const uint32_t r = idx >> 4U;
        const uint32_t c_loc = idx & 15U;
        const uint32_t cc = c_base + c_loc;
        const uint32_t t_loc = t_loc_tile + r;
        const int64_t partial = sRed[0][r][c_loc] + sRed[1][r][c_loc] + sRed[2][r][c_loc] + sRed[3][r][c_loc];
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&Acc_lin_ext[(static_cast<size_t>(dst_slot) * t_count + t_loc) * D + cc]),
            static_cast<unsigned long long>(partial));
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t_loc = t_loc_tile + r;
        const uint32_t t_glob = t_offset + t_loc;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < 16U) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t k = 0U; k < D; ++k) {
                const int64_t xk = static_cast<int64_t>(X[(static_cast<size_t>(sx) * T + t_glob) * D + k]);
                const int64_t wv = static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D + cc) * 3ULL));
                acc += xk * wv;
            }
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&Acc_lin_ext[(static_cast<size_t>(dst_slot) * t_count + t_loc) * D + cc]),
                static_cast<unsigned long long>(acc));
        }
    }
#endif
}

// Constant-Work Full-Container LinearPool Micro-Op Scatter (Scalar Int64 mode)
// Grid: (I_mm <= 524288, ceil(t_count / 16) <= 16384), Block: D threads (16 or 128)
__global__ void kernel_dense_mm_scatter_scalar(
    uint32_t I_mm,
    uint32_t N_lin,
    uint32_t R_cap,
    uint32_t T,
    uint32_t t_offset,
    uint32_t t_count,
    uint32_t D,
    const uint32_t* __restrict__ is_real_mm,
    const uint32_t* __restrict__ src_X,
    const uint32_t* __restrict__ acc_slot,
    const uint32_t* __restrict__ wid,
    const uint8_t*  __restrict__ W_packed,
    const int32_t*  __restrict__ X,
    int64_t* __restrict__ Acc_lin_ext) {
    const uint32_t i = blockIdx.x;
    const uint32_t t_loc_tile = blockIdx.y * 16U;
    const uint32_t c = threadIdx.x;
    if (i >= I_mm || t_loc_tile >= t_count || c >= D) return;

    __shared__ int32_t s_x[128];
    const uint32_t real_m = is_real_mm[i];
    const uint32_t sx = src_X[i];
    const uint32_t wid_eff = real_m ? wid[i] : (i % R_cap);
    const uint32_t dst_slot = real_m ? acc_slot[i] : (N_lin + (i & (LIN_ACC_SINK_BUCKETS - 1U)));
    const uint8_t* w_tile = W_packed + static_cast<size_t>(wid_eff) * D * D * 3ULL;
    const uint32_t rows_active = (t_count - t_loc_tile < 16U) ? (t_count - t_loc_tile) : 16U;

    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t_loc = t_loc_tile + r;
        s_x[c] = X[(static_cast<size_t>(sx) * T + (t_offset + t_loc)) * D + c];
        __syncthreads();
        int64_t acc = 0LL;
        for (uint32_t k = 0U; k < D; ++k) {
            acc += static_cast<int64_t>(s_x[k]) *
                   static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D + c) * 3ULL));
        }
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&Acc_lin_ext[(static_cast<size_t>(dst_slot) * t_count + t_loc) * D + c]),
            static_cast<unsigned long long>(acc));
        __syncthreads();
    }
}

// Branchless Tiled LinearPool Epilogue across slot chunk [u_offset, u_offset + u_count) & time tile [t_offset, t_offset + t_count)
__global__ void kernel_dense_linear_epilogue(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t N_lin,
    uint32_t t_offset,
    uint32_t t_count,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const int32_t*  __restrict__ X,
    const int64_t*  __restrict__ Acc_lin_chunk,
    int32_t* __restrict__ Q_lin,
    int32_t* __restrict__ Res_lin,
    int64_t* __restrict__ Z_lin,
    int32_t* __restrict__ Y_lin) {
    const uint32_t t_loc = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= N_lin || t_loc >= t_count || c >= D) return;

    const size_t acc_idx = (static_cast<size_t>(u) * t_count + t_loc) * D + c;
    const size_t out_idx = (static_cast<size_t>(u_loc) * t_count + t_loc) * D + c;
    const int32_t q = sat_round_shift12(Acc_lin_chunk[acc_idx]);
    const int32_t rv = X[(static_cast<size_t>(src_res[u]) * T + (t_offset + t_loc)) * D + c];
    const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(beta[static_cast<size_t>(u) * D + c]) +
                      static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
    Q_lin[out_idx] = q;
    Res_lin[out_idx] = rv;
    Z_lin[out_idx] = z;
    Y_lin[out_idx] = static_cast<int32_t>(clamp_int24(z));
}

// Branchless full-container RMSNorm witness (tiled across slots & groups with spread idle sink buckets)
__global__ void kernel_dense_norm_init_grp(
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ eps_scaled,
    uint64_t* __restrict__ Sigma_grp_ext) {
    const uint64_t total = static_cast<uint64_t>(G_norm + NORM_GRP_SINK_BUCKETS) * T;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t g = static_cast<uint32_t>(idx / T);
    Sigma_grp_ext[idx] = (g < G_norm) ? eps_scaled[g] : 1ULL;
}

__global__ void kernel_dense_norm_slot_part(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_norm,
    uint32_t G_norm,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ is_real_norm,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ grp_id,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ U_norm,
    int32_t*  __restrict__ U_eff,
    uint64_t* __restrict__ sigma_part,
    uint64_t* __restrict__ Sigma_grp_ext) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_norm || t >= T || c >= D) return;

    __shared__ uint64_t s_sq[128];
    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t un = X[(static_cast<size_t>(src_norm[u]) * T + t) * D + c];
    const int32_t ue = static_cast<int32_t>(valid_norm_col[static_cast<size_t>(u) * D + c]) * un;
    U_norm[out_idx] = un;
    U_eff[out_idx] = ue;
    s_sq[c] = static_cast<uint64_t>(static_cast<int64_t>(ue) * static_cast<int64_t>(ue));
    __syncthreads();

    for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
        if (c < st) s_sq[c] += s_sq[c + st];
        __syncthreads();
    }
    if (c == 0U) {
        const uint64_t sp = s_sq[0];
        sigma_part[static_cast<size_t>(u_loc) * T + t] = sp;
        const uint32_t g_dst = is_real_norm[u] ? grp_id[u] : (G_norm + (u & (NORM_GRP_SINK_BUCKETS - 1U)));
        const size_t gi = static_cast<size_t>(g_dst) * T + t;
        atomicAdd(reinterpret_cast<unsigned long long*>(&Sigma_grp_ext[gi]), static_cast<unsigned long long>(sp));
    }
}

__global__ void kernel_dense_norm_grp_inv(
    uint32_t g_offset,
    uint32_t g_count,
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ num_scale,
    const uint64_t* __restrict__ Sigma_grp_ext,
    uint64_t* __restrict__ sigma_grp,
    uint64_t* __restrict__ h_half,
    uint64_t* __restrict__ b_odd,
    uint64_t* __restrict__ r_inv_full,
    uint64_t* __restrict__ rem_inv) {
    const uint64_t loc_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_idx >= static_cast<uint64_t>(g_count) * T) return;
    const uint32_t g_loc = static_cast<uint32_t>(loc_idx / T);
    const uint32_t t = static_cast<uint32_t>(loc_idx - static_cast<uint64_t>(g_loc) * T);
    const uint32_t g = g_offset + g_loc;
    if (g >= G_norm) return;
    const uint64_t glob_idx = static_cast<uint64_t>(g) * T + t;
    const uint64_t sig = isqrt_u64(Sigma_grp_ext[glob_idx]);
    const uint64_t hh = sig >> 1ULL;
    const uint64_t bo = sig & 1ULL;
    const uint64_t num = num_scale[g] + hh;
    const uint64_t ri = num / sig;
    sigma_grp[loc_idx] = sig;
    h_half[loc_idx] = hh;
    b_odd[loc_idx] = bo;
    r_inv_full[glob_idx] = ri;
    rem_inv[loc_idx] = num - ri * sig;
}

__global__ void kernel_dense_norm_slot_out(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_norm,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ grp_id,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ gamma,
    const int32_t*  __restrict__ X,
    const uint64_t* __restrict__ r_inv,
    uint64_t* __restrict__ r_slot,
    int32_t*  __restrict__ N_mid,
    int32_t*  __restrict__ Y_norm) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_norm || t >= T || c >= D) return;

    const uint64_t ri = r_inv[static_cast<size_t>(grp_id[u]) * T + t];
    if (c == 0U) r_slot[static_cast<size_t>(u_loc) * T + t] = ri;
    const int32_t un = X[(static_cast<size_t>(src_norm[u]) * T + t) * D + c];
    const int32_t ue = static_cast<int32_t>(valid_norm_col[static_cast<size_t>(u) * D + c]) * un;
    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t nm = sat_round_shift12(static_cast<int64_t>(ue) * static_cast<int64_t>(ri));
    N_mid[out_idx] = nm;
    Y_norm[out_idx] = sat_round_shift12(static_cast<int64_t>(nm) * static_cast<int64_t>(gamma[static_cast<size_t>(u) * D + c]));
}

__global__ void kernel_dense_rope_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_rope,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ Omega,
    const int32_t*  __restrict__ cos_lut,
    const int32_t*  __restrict__ sin_lut,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ U_rope,
    uint32_t* __restrict__ q_rot,
    uint32_t* __restrict__ phi_rot,
    uint32_t* __restrict__ lo_rot,
    int32_t*  __restrict__ c_raw,
    int32_t*  __restrict__ s_raw,
    int32_t*  __restrict__ c_rot,
    int32_t*  __restrict__ s_rot,
    int32_t*  __restrict__ Y_rope) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t mi = threadIdx.x;
    const uint32_t half = D >> 1U;
    if (u_loc >= u_count || u >= B_rope || t >= T || mi >= half) return;

    const size_t h_idx = (static_cast<size_t>(u_loc) * T + t) * half + mi;
    const size_t d_idx = (static_cast<size_t>(u_loc) * T + t) * D + 2U * mi;
    const size_t x_idx = (static_cast<size_t>(src_rope[u]) * T + t) * D + 2U * mi;

    const int32_t ue = X[x_idx];
    const int32_t uo = X[x_idx + 1U];
    U_rope[d_idx] = ue;
    U_rope[d_idx + 1U] = uo;

    const uint64_t ph = static_cast<uint64_t>(t) * static_cast<uint64_t>(Omega[static_cast<size_t>(u) * half + mi]);
    const uint32_t qr = static_cast<uint32_t>(ph >> 32ULL);
    const uint32_t pr = static_cast<uint32_t>((ph >> 16ULL) & 0xFFFFULL);
    const uint32_t lr = static_cast<uint32_t>(ph & 0xFFFFULL);
    const int32_t craw = cos_lut[pr];
    const int32_t sraw = sin_lut[pr];
    const int64_t amp = static_cast<int64_t>(rope_amp[u]);
    const int32_t crot = sat_round_shift12(static_cast<int64_t>(craw) * amp);
    const int32_t srot = sat_round_shift12(static_cast<int64_t>(sraw) * amp);

    q_rot[h_idx] = qr;
    phi_rot[h_idx] = pr;
    lo_rot[h_idx] = lr;
    c_raw[h_idx] = craw;
    s_raw[h_idx] = sraw;
    c_rot[h_idx] = crot;
    s_rot[h_idx] = srot;
    Y_rope[d_idx]      = sat_round_shift12(static_cast<int64_t>(ue) * crot - static_cast<int64_t>(uo) * srot);
    Y_rope[d_idx + 1U] = sat_round_shift12(static_cast<int64_t>(ue) * srot + static_cast<int64_t>(uo) * crot);
}

__global__ void kernel_dense_swiglu_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_swiglu,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const int32_t*  __restrict__ silu_lut,
    const int32_t*  __restrict__ X,
    int32_t* __restrict__ U_gate,
    int32_t* __restrict__ V_up,
    int32_t* __restrict__ S_silu,
    int32_t* __restrict__ Y_swiglu) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_swiglu || t >= T || c >= D) return;

    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t ug = X[(static_cast<size_t>(src_gate[u]) * T + t) * D + c];
    const int32_t vu = X[(static_cast<size_t>(src_up[u]) * T + t) * D + c];
    const int32_t ss = dev_lookup_silu(silu_lut, ug);
    U_gate[out_idx] = ug;
    V_up[out_idx] = vu;
    S_silu[out_idx] = ss;
    Y_swiglu[out_idx] = sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(vu));
}

// Branchless head-tiled AttentionPool witness across [h_offset, h_offset + h_count) (Grid: (T, h_count), Block: D)
__global__ void kernel_dense_attn_witness(
    uint32_t h_offset,
    uint32_t h_count,
    uint32_t B_attn,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ Q_attn,
    int32_t*  __restrict__ K_attn,
    int32_t*  __restrict__ V_attn,
    int32_t*  __restrict__ Q_hat,
    uint32_t* __restrict__ M_win,
    uint32_t* __restrict__ b_out,
    uint32_t* __restrict__ d_in,
    uint32_t* __restrict__ d_out,
    int64_t*  __restrict__ S_qk,
    int64_t*  __restrict__ r_qk,
    int64_t*  __restrict__ m_max,
    uint32_t* __restrict__ j_peak,
    int64_t*  __restrict__ u_diff,
    uint32_t* __restrict__ b_big,
    uint32_t* __restrict__ u_idx,
    int64_t*  __restrict__ d_big,
    uint32_t* __restrict__ raw_exp,
    uint32_t* __restrict__ m_keep,
    uint32_t* __restrict__ E_attn,
    int64_t*  __restrict__ Z_attn,
    int64_t*  __restrict__ Acc_attn,
    int32_t*  __restrict__ O_attn,
    uint64_t* __restrict__ rem_attn) {
    const uint32_t t = blockIdx.x;
    const uint32_t h_loc = blockIdx.y;
    const uint32_t h = h_offset + h_loc;
    const uint32_t c = threadIdx.x;
    if (h_loc >= h_count || h >= B_attn || t >= T || c >= D) return;

    __shared__ int32_t s_qhat[128];
    __shared__ int64_t s_red[128];
    __shared__ int64_t s_mmax;

    const size_t td_idx = (static_cast<size_t>(h_loc) * T + t) * D + c;
    const size_t ht = static_cast<size_t>(h_loc) * T + t;
    const size_t tt_base = ht * T;

    const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * T + t) * D + c];
    const int32_t kv = X[(static_cast<size_t>(src_K[h]) * T + t) * D + c];
    const int32_t vv = X[(static_cast<size_t>(src_V[h]) * T + t) * D + c];
    const int32_t qh = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    Q_attn[td_idx] = qv;
    K_attn[td_idx] = kv;
    V_attn[td_idx] = vv;
    Q_hat[td_idx] = qh;
    s_qhat[c] = qh;
    __syncthreads();

    const int64_t w_swa = static_cast<int64_t>(W_swa[h]);
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * T * D;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * T * D;

    int64_t best_sc = INT64_MIN;
    uint32_t best_j = 0U;

    for (uint32_t j = 0U; j < T; ++j) {
        s_red[c] = static_cast<int64_t>(s_qhat[c]) * static_cast<int64_t>(k_base[static_cast<size_t>(j) * D + c]);
        __syncthreads();
        for (uint32_t st = D >> 1U; st > 0U; st >>= 1U) {
            if (c < st) s_red[c] += s_red[c + st];
            __syncthreads();
        }
        if (c == 0U) {
            const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
            const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
            const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
            const uint32_t bo = i_causal - mw;
            M_win[tt_base + j] = mw;
            b_out[tt_base + j] = bo;
            d_in[tt_base + j] = mw ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
            d_out[tt_base + j] = bo ? static_cast<uint32_t>(diff - w_swa) : 0U;

            const int64_t dot = s_red[0];
            const int64_t sqk = (dot + Q12_HALF) >> Q12_SHIFT;
            const int64_t rqk = (dot + Q12_HALF) - (sqk << Q12_SHIFT);
            S_qk[tt_base + j] = sqk;
            r_qk[tt_base + j] = rqk;
            if (mw == 1U && sqk > best_sc) {
                best_sc = sqk;
                best_j = j;
            }
        }
        __syncthreads();
    }

    if (c == 0U) {
        m_max[ht] = best_sc;
        j_peak[ht] = best_j;
        s_mmax = best_sc;
    }
    __syncthreads();
    const int64_t mm = s_mmax;

    int64_t z_sum = 0LL;
    int64_t acc_c = 0LL;
    for (uint32_t j = 0U; j < T; ++j) {
        const uint32_t mw = M_win[tt_base + j];
        const int64_t ud = mw ? (mm - S_qk[tt_base + j]) : 0LL;
        const uint32_t bb = (ud >= 65536LL) ? 1U : 0U;
        const uint32_t ui = bb ? 0U : static_cast<uint32_t>(ud);
        const uint32_t rexp = static_cast<uint32_t>(exp18_lut[ui]);
        const uint32_t mk = mw * (1U - bb);
        const uint32_t ea = mk * rexp;
        if (c == 0U) {
            u_diff[tt_base + j] = ud;
            b_big[tt_base + j] = bb;
            u_idx[tt_base + j] = ui;
            d_big[tt_base + j] = bb ? (ud - 65536LL) : 0LL;
            raw_exp[tt_base + j] = rexp;
            m_keep[tt_base + j] = mk;
            E_attn[tt_base + j] = ea;
        }
        z_sum += static_cast<int64_t>(ea);
        acc_c += static_cast<int64_t>(ea) * static_cast<int64_t>(v_base[static_cast<size_t>(j) * D + c]);
    }

    if (c == 0U) Z_attn[ht] = z_sum;
    Acc_attn[td_idx] = acc_c;
    const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
    const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
    const uint64_t ot = num / denom;
    rem_attn[td_idx] = num - denom * ot;
    O_attn[td_idx] = static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
}

}  // namespace

// ============================================================================
// 5. CudaVmEngine Implementation
// ============================================================================

bool cuda_vm_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

struct DeviceWave {
    DeviceBuf<uint32_t> emb_slots;
    DeviceBuf<uint32_t> lin_slots;
    DeviceBuf<uint32_t> norm_groups;
    DeviceBuf<uint32_t> rope_slots;
    DeviceBuf<uint32_t> swiglu_slots;
    DeviceBuf<uint32_t> attn_slots;
};

struct CudaVmEngine::Impl {
    const StaticModelBundle& model;
    const TokenizerSpec& tok;
    CompiledSchedule sched;
    uint32_t max_seq_len = 0;

    // Device LUTs (copied directly from PublicLuts::instance())
    DeviceBuf<int32_t> d_silu_lut;
    DeviceBuf<int32_t> d_exp18_lut;
    DeviceBuf<int32_t> d_cos_lut;
    DeviceBuf<int32_t> d_sin_lut;

    // Device tokenizer bitmaps
    DeviceBuf<uint8_t> d_valid_vocab;

    // Device static model tables
    DeviceBuf<uint8_t>  d_W_packed;
    DeviceBuf<uint32_t> d_is_real_emb, d_dst_emb, d_emb_base;
    DeviceBuf<uint32_t> d_is_real_mm, d_src_X, d_acc_slot, d_wid;
    DeviceBuf<uint32_t> d_lin_mm_offsets, d_lin_mm_src_x, d_lin_mm_wid;
    DeviceBuf<uint32_t> d_dst_lin, d_res_en, d_src_res;
    DeviceBuf<int32_t>  d_beta;
    DeviceBuf<uint32_t> d_norm_grp_offsets, d_norm_grp_slots;
    DeviceBuf<uint32_t> d_is_real_norm, d_src_norm, d_dst_norm, d_grp_id, d_valid_norm_col;
    DeviceBuf<int32_t>  d_gamma;
    DeviceBuf<uint64_t> d_eps_scaled, d_num_scale;
    DeviceBuf<uint32_t> d_src_rope, d_dst_rope, d_rope_amp, d_Omega;
    DeviceBuf<uint32_t> d_src_gate, d_src_up, d_dst_swiglu;
    DeviceBuf<uint32_t> d_src_Q, d_src_K, d_src_V, d_dst_O, d_q_scale, d_W_swa;

    // Device topological waves (used for fast serving & active forward X)
    std::vector<DeviceWave> d_waves;

    // Constant-work idle complement descriptors (for G8 timing closure in run_batch_witness)
    uint32_t idle_mm_count = 0;
    uint32_t idle_lin_slots_count = 0;
    uint32_t idle_attn_count = 0;
    DeviceBuf<uint32_t> d_idle_lin_slots;
    DeviceBuf<uint32_t> d_idle_mm_offsets;
    DeviceBuf<uint32_t> d_idle_mm_src_x;
    DeviceBuf<uint32_t> d_idle_mm_wid;
    DeviceBuf<uint32_t> d_idle_dst_lin;
    DeviceBuf<uint32_t> d_idle_res_en;
    DeviceBuf<uint32_t> d_idle_src_res;
    DeviceBuf<int32_t>  d_idle_beta;
    DeviceBuf<unsigned int> d_idle_sink;  // Race-free atomicAdd sink (IDLE_SINK_BUCKETS * D; 2 MiB at D=128)

    // Device activation bus X[S_cap, max_seq_len, D]
    DeviceBuf<int32_t>  d_X;
    DeviceBuf<uint32_t> d_tok_ids;
    DeviceBuf<int32_t>  d_logits_row;
    DeviceBuf<uint32_t> d_win_id;

    Impl(const StaticModelBundle& m, const TokenizerSpec& t, uint32_t max_seq)
        : model(m), tok(t), sched(CompiledSchedule::build(m)),
          max_seq_len(std::min<uint32_t>(max_seq, m.tier.T_max)) {
        if (max_seq_len < 2U) max_seq_len = 2U;
        if (!cuda_vm_available()) {
            throw std::runtime_error("No CUDA GPU device available");
        }

        const auto& luts = PublicLuts::instance();
        std::vector<int32_t> h_silu(T_FN_SILU_SIZE);
        for (uint32_t i = 0; i < T_FN_SILU_SIZE; ++i) {
            h_silu[i] = luts.lookup_silu(static_cast<int32_t>(i) - 65536);
        }
        std::vector<int32_t> h_exp18(T_FN_EXP18_SIZE);
        std::vector<int32_t> h_cos(T_FN_COS_SIZE);
        std::vector<int32_t> h_sin(T_FN_SIN_SIZE);
        for (uint32_t i = 0; i < 65536U; ++i) {
            h_exp18[i] = luts.lookup_exp18(static_cast<int32_t>(i));
            h_cos[i] = luts.lookup_cos(i);
            h_sin[i] = luts.lookup_sin(i);
        }
        d_silu_lut.upload(h_silu);
        d_exp18_lut.upload(h_exp18);
        d_cos_lut.upload(h_cos);
        d_sin_lut.upload(h_sin);

        d_valid_vocab.upload(tok.valid_vocab);

        d_W_packed.upload(model.W_packed);
        d_is_real_emb.upload(model.is_real_emb);
        d_dst_emb.upload(model.dst_emb);
        d_emb_base.upload(model.emb_base);
        d_is_real_mm.upload(model.is_real_mm);
        d_src_X.upload(model.src_X);
        d_acc_slot.upload(model.acc_slot);
        d_wid.upload(model.wid);
        d_lin_mm_offsets.upload(sched.lin_mm_offsets);
        d_lin_mm_src_x.upload(sched.lin_mm_src_x);
        d_lin_mm_wid.upload(sched.lin_mm_wid);
        d_dst_lin.upload(model.dst_lin);
        d_res_en.upload(model.res_en);
        d_src_res.upload(model.src_res);
        d_beta.upload(model.beta);
        d_norm_grp_offsets.upload(sched.norm_grp_offsets);
        d_norm_grp_slots.upload(sched.norm_grp_slots);
        d_is_real_norm.upload(model.is_real_norm);
        d_src_norm.upload(model.src_norm);
        d_dst_norm.upload(model.dst_norm);
        d_grp_id.upload(model.grp_id);
        d_valid_norm_col.upload(model.valid_norm_col);
        d_gamma.upload(model.gamma);
        d_eps_scaled.upload(model.eps_scaled);
        d_num_scale.upload(model.num_scale);
        d_src_rope.upload(model.src_rope);
        d_dst_rope.upload(model.dst_rope);
        d_rope_amp.upload(model.rope_amp);
        d_Omega.upload(model.Omega);
        d_src_gate.upload(model.src_gate);
        d_src_up.upload(model.src_up);
        d_dst_swiglu.upload(model.dst_swiglu);
        d_src_Q.upload(model.src_Q);
        d_src_K.upload(model.src_K);
        d_src_V.upload(model.src_V);
        d_dst_O.upload(model.dst_O);
        d_q_scale.upload(model.q_scale);
        d_W_swa.upload(model.W_swa);

        d_waves.resize(sched.waves.size());
        for (size_t w = 0; w < sched.waves.size(); ++w) {
            d_waves[w].emb_slots.upload(sched.waves[w].emb_slots);
            d_waves[w].lin_slots.upload(sched.waves[w].lin_slots);
            d_waves[w].norm_groups.upload(sched.waves[w].norm_groups);
            d_waves[w].rope_slots.upload(sched.waves[w].rope_slots);
            d_waves[w].swiglu_slots.upload(sched.waves[w].swiglu_slots);
            d_waves[w].attn_slots.upload(sched.waves[w].attn_slots);
        }

        // Precompute G8 constant-work idle complement descriptors
        const uint32_t active_mm = static_cast<uint32_t>(sched.lin_mm_wid.size());
        idle_mm_count = (model.tier.I_mm > active_mm) ? (model.tier.I_mm - active_mm) : 0U;
        if (idle_mm_count > 0U) {
            // Group idle micro-ops into chunks of 16 (matching typical real slot fanin)
            const uint32_t fanin_chunk = 16U;
            idle_lin_slots_count = (idle_mm_count + fanin_chunk - 1U) / fanin_chunk;
            std::vector<uint32_t> h_slots(idle_lin_slots_count);
            std::vector<uint32_t> h_off(idle_lin_slots_count + 1U, 0U);
            std::vector<uint32_t> h_sx(idle_mm_count, 0U);  // drawer 0 (all zeros)
            std::vector<uint32_t> h_wid(idle_mm_count);
            std::vector<uint32_t> h_dst(idle_lin_slots_count, 0U);  // unused when idle_sink_opt != nullptr
            std::vector<uint32_t> h_ren(idle_lin_slots_count, 0U);
            std::vector<uint32_t> h_sres(idle_lin_slots_count, 0U);
            std::vector<int32_t>  h_beta(static_cast<size_t>(idle_lin_slots_count) * model.tier.D, 0);
            for (uint32_t s = 0; s < idle_lin_slots_count; ++s) {
                h_slots[s] = s;
                h_off[s + 1U] = std::min<uint32_t>((s + 1U) * fanin_chunk, idle_mm_count);
            }
            // Spread across distinct HBM weight tiles to defeat L2-hit cache timing shortcuts on W[0]
            uint32_t k = 0U;
            for (uint32_t i = 0; i < model.tier.I_mm && k < idle_mm_count; ++i) {
                if (model.is_real_mm[i] == 0U) {
                    h_wid[k++] = i % model.tier.R_cap;
                }
            }
            d_idle_lin_slots.upload(h_slots);
            d_idle_mm_offsets.upload(h_off);
            d_idle_mm_src_x.upload(h_sx);
            d_idle_mm_wid.upload(h_wid);
            d_idle_dst_lin.upload(h_dst);
            d_idle_res_en.upload(h_ren);
            d_idle_src_res.upload(h_sres);
            d_idle_beta.upload(h_beta);
        }
        uint32_t active_attn = 0U;
        for (uint32_t h = 0; h < model.tier.B_attn; ++h) active_attn += model.is_real_attn[h];
        idle_attn_count = (model.tier.B_attn > active_attn) ? (model.tier.B_attn - active_attn) : 0U;

        const size_t x_elems = static_cast<size_t>(model.tier.S_cap) * max_seq_len * model.tier.D;
        d_X.alloc(x_elems);
        d_X.zero();
        d_idle_sink.alloc(static_cast<size_t>(IDLE_SINK_BUCKETS) * model.tier.D);
        d_idle_sink.zero();
        d_tok_ids.alloc(max_seq_len);
        d_logits_row.alloc(tok.V_pad);
        d_win_id.alloc(1);
    }

    void run_waves_range(
        uint32_t t_start,
        uint32_t t_count,
        uint32_t stride_T,
        CudaLinearKernelMode mode,
        bool full_causal_attn) {
        const uint32_t D = model.tier.D;
        for (size_t w = 0; w < d_waves.size(); ++w) {
            const auto& dw = d_waves[w];
            if (dw.emb_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.emb_slots.count));
                kernel_wave_embed<<<grid, D>>>(
                    dw.emb_slots.ptr, static_cast<uint32_t>(dw.emb_slots.count),
                    d_dst_emb.ptr, d_emb_base.ptr, d_W_packed.ptr, d_tok_ids.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.lin_slots.count > 0) {
                if (mode == CudaLinearKernelMode::PTX_IMMA_3X3) {
                    const uint32_t col_tiles = (D == 128U) ? 8U : 1U;
                    dim3 grid(static_cast<uint32_t>(dw.lin_slots.count) * col_tiles, (t_count + 15U) / 16U);
                    kernel_wave_linear_imma<<<grid, 128>>>(
                        dw.lin_slots.ptr, static_cast<uint32_t>(dw.lin_slots.count),
                        d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                        d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, D, d_X.ptr, nullptr);
                } else {
                    dim3 grid(t_count, static_cast<uint32_t>(dw.lin_slots.count));
                    kernel_wave_linear_scalar<<<grid, D>>>(
                        dw.lin_slots.ptr, static_cast<uint32_t>(dw.lin_slots.count),
                        d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                        d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, D, d_X.ptr, nullptr);
                }
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.norm_groups.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.norm_groups.count));
                kernel_wave_rmsnorm<<<grid, D>>>(
                    dw.norm_groups.ptr, static_cast<uint32_t>(dw.norm_groups.count),
                    d_norm_grp_offsets.ptr, d_norm_grp_slots.ptr,
                    d_src_norm.ptr, d_dst_norm.ptr, d_valid_norm_col.ptr, d_gamma.ptr,
                    d_eps_scaled.ptr, d_num_scale.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.rope_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.rope_slots.count));
                kernel_wave_rope<<<grid, D / 2U>>>(
                    dw.rope_slots.ptr, static_cast<uint32_t>(dw.rope_slots.count),
                    d_src_rope.ptr, d_dst_rope.ptr, d_rope_amp.ptr, d_Omega.ptr,
                    d_cos_lut.ptr, d_sin_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.swiglu_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.swiglu_slots.count));
                kernel_wave_swiglu<<<grid, D>>>(
                    dw.swiglu_slots.ptr, static_cast<uint32_t>(dw.swiglu_slots.count),
                    d_src_gate.ptr, d_src_up.ptr, d_dst_swiglu.ptr, d_silu_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.attn_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.attn_slots.count));
                kernel_wave_attn<<<grid, D>>>(
                    dw.attn_slots.ptr, static_cast<uint32_t>(dw.attn_slots.count),
                    d_src_Q.ptr, d_src_K.ptr, d_src_V.ptr, d_dst_O.ptr,
                    d_q_scale.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                    t_start, t_count, stride_T, D, full_causal_attn, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    // Complementary constant-work idle execution so total forward work in run_batch_witness == exact container capacity
    void run_idle_complement(uint32_t T, CudaLinearKernelMode mode) {
        const uint32_t D = model.tier.D;
        if (idle_lin_slots_count > 0U) {
            if (mode == CudaLinearKernelMode::PTX_IMMA_3X3) {
                const uint32_t col_tiles = (D == 128U) ? 8U : 1U;
                dim3 grid(idle_lin_slots_count * col_tiles, (T + 15U) / 16U);
                kernel_wave_linear_imma<<<grid, 128>>>(
                    d_idle_lin_slots.ptr, idle_lin_slots_count,
                    d_idle_mm_offsets.ptr, d_idle_mm_src_x.ptr, d_idle_mm_wid.ptr,
                    d_idle_dst_lin.ptr, d_idle_res_en.ptr, d_idle_src_res.ptr, d_idle_beta.ptr,
                    d_W_packed.ptr, 0U, T, T, D, d_X.ptr, d_idle_sink.ptr);
            } else {
                dim3 grid(T, idle_lin_slots_count);
                kernel_wave_linear_scalar<<<grid, D>>>(
                    d_idle_lin_slots.ptr, idle_lin_slots_count,
                    d_idle_mm_offsets.ptr, d_idle_mm_src_x.ptr, d_idle_mm_wid.ptr,
                    d_idle_dst_lin.ptr, d_idle_res_en.ptr, d_idle_src_res.ptr, d_idle_beta.ptr,
                    d_W_packed.ptr, 0U, T, T, D, d_X.ptr, d_idle_sink.ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());
        }
        if (idle_attn_count > 0U) {
            dim3 grid(T, idle_attn_count);
            kernel_idle_attn_complement<<<grid, D>>>(
                idle_attn_count, T, D, d_exp18_lut.ptr, d_X.ptr, d_idle_sink.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());
        }
    }
};

CudaVmEngine::CudaVmEngine(const StaticModelBundle& model, const TokenizerSpec& tok, uint32_t max_seq_len)
    : impl_(std::make_unique<Impl>(model, tok, max_seq_len)) {}

CudaVmEngine::~CudaVmEngine() = default;

GenerationResult CudaVmEngine::generate_greedy(
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode) {
    auto& imp = *impl_;
    const auto& tier = imp.model.tier;
    imp.tok.validate_for_tier(tier);
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    const uint64_t p_len64 = static_cast<uint64_t>(prompt.size());
    if (p_len64 >= static_cast<uint64_t>(tier.T_max)) {
        throw std::invalid_argument("Prompt leaves zero generation budget under T_max");
    }
    const uint64_t required_total = std::min<uint64_t>(
        p_len64 + static_cast<uint64_t>(max_new_tokens), static_cast<uint64_t>(tier.T_max));
    if (required_total > static_cast<uint64_t>(imp.max_seq_len)) {
        throw std::invalid_argument("prompt_len + max_new_tokens exceeds CudaVmEngine max_seq_len");
    }
    const uint32_t p_len = static_cast<uint32_t>(p_len64);
    for (uint32_t tid : prompt) {
        if (tid >= imp.tok.V_tok || imp.tok.valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid prompt token ID");
        }
    }
    const uint32_t eff_budget = static_cast<uint32_t>(required_total - p_len64);
    const uint32_t D = tier.D;
    const uint32_t s_logit_base = tier.S_cap - imp.tok.B_V;

    imp.d_X.zero();
    AZKP_CUDA_CHECK(cudaMemcpy(imp.d_tok_ids.ptr, prompt.data(), p_len * sizeof(uint32_t), cudaMemcpyHostToDevice));

    GenerationResult res;
    res.response_tokens.reserve(eff_budget);
    res.checked_logits.reserve(static_cast<size_t>(eff_budget) * imp.tok.V_pad);
    std::vector<int32_t> h_logits(imp.tok.V_pad);

    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_start = std::chrono::steady_clock::now();

    imp.run_waves_range(0U, p_len, imp.max_seq_len, mode, /*full_causal_attn=*/true);
    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_prefill = std::chrono::steady_clock::now();

    uint32_t cur_t = p_len - 1U;
    for (uint32_t step = 0; step < eff_budget; ++step) {
        kernel_gather_logits_row<<<imp.tok.B_V, D>>>(
            imp.d_X.ptr, s_logit_base, imp.tok.B_V, cur_t, imp.max_seq_len, D, imp.d_logits_row.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());
        kernel_greedy_argmax<<<1, 256>>>(
            imp.d_logits_row.ptr, imp.d_valid_vocab.ptr, imp.tok.V_pad, imp.d_win_id.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());

        uint32_t win_id = 0U;
        AZKP_CUDA_CHECK(cudaMemcpy(&win_id, imp.d_win_id.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        AZKP_CUDA_CHECK(cudaMemcpy(h_logits.data(), imp.d_logits_row.ptr,
                                   imp.tok.V_pad * sizeof(int32_t), cudaMemcpyDeviceToHost));

        res.response_tokens.push_back(win_id);
        res.checked_logits.insert(res.checked_logits.end(), h_logits.begin(), h_logits.end());

        if (imp.tok.is_eos[win_id] == 1U || (step + 1U) >= eff_budget) {
            break;
        }
        ++cur_t;
        AZKP_CUDA_CHECK(cudaMemcpy(imp.d_tok_ids.ptr + cur_t, &win_id, sizeof(uint32_t), cudaMemcpyHostToDevice));
        imp.run_waves_range(cur_t, 1U, imp.max_seq_len, mode, /*full_causal_attn=*/true);
    }

    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_end = std::chrono::steady_clock::now();

    imp.tok.validate_online_io(prompt, res.response_tokens, max_new_tokens, tier);
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.tokens_per_sec = (res.total_ms > 0.0)
                             ? (static_cast<double>(res.response_tokens.size()) * 1000.0 / res.total_ms)
                             : 0.0;
    return res;
}

BatchWitnessBus CudaVmEngine::run_batch_witness(
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode,
    bool materialize_aux_tables) {
    auto& imp = *impl_;
    const auto& m = imp.model;
    const auto& tier = m.tier;
    const auto& tok = imp.tok;
    tok.validate_online_io(prompt, response, max_new_tokens, tier);

    const uint32_t D = tier.D;
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);
    const uint32_t T = sdims.T;
    if (T > imp.max_seq_len) {
        throw std::invalid_argument("Padded T exceeds CudaVmEngine max_seq_len");
    }

    BatchWitnessBus bus;
    bus.T = T;
    bus.K_pad = sdims.K_pad;
    bus.P_len = sdims.prompt_len;
    bus.R_len = sdims.response_len;
    bus.has_aux_tables = materialize_aux_tables;

    const uint32_t x0 = prompt[0];
    bus.tok.assign(T, x0);
    for (uint32_t i = 0; i < sdims.prompt_len; ++i) bus.tok[i] = prompt[i];
    for (uint32_t i = 0; i + 1U < sdims.response_len; ++i) bus.tok[sdims.prompt_len + i] = response[i];

    bus.q_tok.resize(T);
    bus.r_tok.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        bus.q_tok[t] = bus.tok[t] / D;
        bus.r_tok[t] = bus.tok[t] % D;
    }
    bus.mu_chk.assign(T, 0U);
    bus.win.assign(T, x0);
    for (uint32_t i = 0; i < sdims.response_len; ++i) {
        const uint32_t pos = sdims.prompt_len - 1U + i;
        bus.mu_chk[pos] = 1U;
        bus.win[pos] = response[i];
    }

    // Zero d_X and execute constant-work forward pass (idle complement uses race-free atomicAdd into d_idle_sink)
    imp.d_X.zero();
    AZKP_CUDA_CHECK(cudaMemcpy(imp.d_tok_ids.ptr, bus.tok.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice));
    imp.run_waves_range(0U, T, T, mode, /*full_causal_attn=*/true);
    imp.run_idle_complement(T, mode);
    AZKP_CUDA_CHECK(cudaDeviceSynchronize());

    // Download X[0..S_cap-1, T, D]
    const size_t x_elems = static_cast<size_t>(tier.S_cap) * T * D;
    imp.d_X.download(bus.X, x_elems);

    // Branchless full-container EmbedPool witness on GPU (tiled <= 256 MiB)
    {
        const size_t emb_t  = static_cast<size_t>(tier.B_emb_max) * T;
        const size_t emb_td = static_cast<size_t>(tier.B_emb_max) * T * D;
        bus.wid_emb.resize(emb_t);
        bus.Y_emb.resize(emb_td);

        const size_t bytes_per_emb = static_cast<size_t>(T) * sizeof(uint32_t) +
                                     static_cast<size_t>(T) * D * sizeof(int32_t);
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (256ULL << 20) / std::max<size_t>(bytes_per_emb, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_emb_max)));

        DeviceBuf<uint32_t> d_qtok, d_rtok, d_wid_emb;
        DeviceBuf<int32_t>  d_Y_emb;
        d_qtok.upload(bus.q_tok);
        d_rtok.upload(bus.r_tok);
        d_wid_emb.alloc(static_cast<size_t>(u_batch) * T);
        d_Y_emb.alloc(static_cast<size_t>(u_batch) * T * D);

        for (uint32_t u_off = 0U; u_off < tier.B_emb_max; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_emb_max - u_off);
            kernel_dense_embed_witness<<<dim3(T, u_cnt), D>>>(
                u_off, u_cnt, tier.B_emb_max, T, D, imp.d_is_real_emb.ptr, imp.d_emb_base.ptr,
                imp.d_W_packed.ptr, d_qtok.ptr, d_rtok.ptr, d_wid_emb.ptr, d_Y_emb.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());
            AZKP_CUDA_CHECK(cudaDeviceSynchronize());
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.wid_emb.data() + static_cast<size_t>(u_off) * T,
                d_wid_emb.ptr,
                static_cast<size_t>(u_cnt) * T * sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Y_emb.data() + static_cast<size_t>(u_off) * T * D,
                d_Y_emb.ptr,
                static_cast<size_t>(u_cnt) * T * D * sizeof(int32_t),
                cudaMemcpyDeviceToHost));
        }
    }

    // Greedy check on Z_logit
    bus.Z_logit.resize(static_cast<size_t>(T) * tok.V_pad);
    const uint32_t s_logit_base = tier.S_cap - tok.B_V;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t b = 0; b < tok.B_V; ++b) {
            const int32_t* src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
            std::memcpy(
                bus.Z_logit.data() + static_cast<size_t>(t) * tok.V_pad + static_cast<size_t>(b) * D,
                src,
                sizeof(int32_t) * D);
        }
    }
    bus.z_star.resize(T);
    bus.delta_greedy.resize(static_cast<size_t>(T) * tok.V_pad);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t zs = bus.Z_logit[static_cast<size_t>(t) * tok.V_pad + bus.win[t]];
        bus.z_star[t] = zs;
        for (uint32_t v = 0; v < tok.V_pad; ++v) {
            const int64_t m_chk = static_cast<int64_t>(bus.mu_chk[t]) * static_cast<int64_t>(tok.valid_vocab[v]);
            const int64_t i_tie = (v < bus.win[t]) ? 1LL : 0LL;
            const int64_t dg = m_chk * (static_cast<int64_t>(zs) -
                                        static_cast<int64_t>(bus.Z_logit[static_cast<size_t>(t) * tok.V_pad + v]) -
                                        i_tie);
            if (dg < 0LL) {
                throw std::runtime_error("Response violates greedy argmax/tie-break in CUDA batch witness");
            }
            bus.delta_greedy[static_cast<size_t>(t) * tok.V_pad + v] = dg;
        }
    }

    if (!materialize_aux_tables) {
        return bus;
    }

    // Constant-Work Full-Container Pool 2: LinearPool (time-tiled MM scatter + slot-tiled epilogue, < 0.7 GiB VRAM)
    {
        const size_t lin_elems = static_cast<size_t>(tier.N_lin) * T * D;
        bus.Acc_lin.resize(lin_elems);
        bus.Q_lin.resize(lin_elems);
        bus.Res_lin.resize(lin_elems);
        bus.Z_lin.resize(lin_elems);
        bus.Y_lin.resize(lin_elems);

        const size_t acc_bytes_per_t16 =
            static_cast<size_t>(tier.N_lin + LIN_ACC_SINK_BUCKETS) * 16ULL * D * sizeof(int64_t);
        const size_t max_t16_tiles = std::max<size_t>(1ULL, (600ULL << 20) / std::max<size_t>(acc_bytes_per_t16, 1ULL));
        const uint32_t t_batch = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(T), max_t16_tiles * 16ULL));

        const size_t ep_bytes_per_slot = static_cast<size_t>(t_batch) * D * 20ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (128ULL << 20) / std::max<size_t>(ep_bytes_per_slot, 1ULL),
            1ULL,
            static_cast<size_t>(tier.N_lin)));

        DeviceBuf<int64_t> d_Acc_ext, d_Z;
        DeviceBuf<int32_t> d_Q, d_Res, d_Y;
        d_Acc_ext.alloc(static_cast<size_t>(tier.N_lin + LIN_ACC_SINK_BUCKETS) * t_batch * D);
        d_Q.alloc(static_cast<size_t>(u_batch) * t_batch * D);
        d_Res.alloc(static_cast<size_t>(u_batch) * t_batch * D);
        d_Z.alloc(static_cast<size_t>(u_batch) * t_batch * D);
        d_Y.alloc(static_cast<size_t>(u_batch) * t_batch * D);

        std::vector<int64_t> h_acc, h_z;
        std::vector<int32_t> h_q, h_res, h_y;
        if (t_batch < T) {
            const size_t stg_elems = static_cast<size_t>(u_batch) * t_batch * D;
            h_acc.resize(stg_elems);
            h_q.resize(stg_elems);
            h_res.resize(stg_elems);
            h_z.resize(stg_elems);
            h_y.resize(stg_elems);
        }

        for (uint32_t t_off = 0U; t_off < T; t_off += t_batch) {
            const uint32_t t_cnt = std::min<uint32_t>(t_batch, T - t_off);
            AZKP_CUDA_CHECK(cudaMemset(
                d_Acc_ext.ptr, 0,
                static_cast<size_t>(tier.N_lin + LIN_ACC_SINK_BUCKETS) * t_cnt * D * sizeof(int64_t)));

            if (mode == CudaLinearKernelMode::PTX_IMMA_3X3) {
                const uint32_t col_tiles = (D == 128U) ? 8U : 1U;
                dim3 grid_mm(tier.I_mm * col_tiles, (t_cnt + 15U) / 16U);
                kernel_dense_mm_scatter_imma<<<grid_mm, 128>>>(
                    tier.I_mm, tier.N_lin, tier.R_cap, T, t_off, t_cnt, D,
                    imp.d_is_real_mm.ptr, imp.d_src_X.ptr, imp.d_acc_slot.ptr, imp.d_wid.ptr,
                    imp.d_W_packed.ptr, imp.d_X.ptr, d_Acc_ext.ptr);
            } else {
                dim3 grid_mm(tier.I_mm, (t_cnt + 15U) / 16U);
                kernel_dense_mm_scatter_scalar<<<grid_mm, D>>>(
                    tier.I_mm, tier.N_lin, tier.R_cap, T, t_off, t_cnt, D,
                    imp.d_is_real_mm.ptr, imp.d_src_X.ptr, imp.d_acc_slot.ptr, imp.d_wid.ptr,
                    imp.d_W_packed.ptr, imp.d_X.ptr, d_Acc_ext.ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());

            if (t_cnt == T) {
                AZKP_CUDA_CHECK(cudaDeviceSynchronize());
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.Acc_lin.data(), d_Acc_ext.ptr, lin_elems * sizeof(int64_t), cudaMemcpyDeviceToHost));
            }

            for (uint32_t u_off = 0U; u_off < tier.N_lin; u_off += u_batch) {
                const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.N_lin - u_off);
                kernel_dense_linear_epilogue<<<dim3(t_cnt, u_cnt), D>>>(
                    u_off, u_cnt, tier.N_lin, t_off, t_cnt, T, D,
                    imp.d_res_en.ptr, imp.d_src_res.ptr, imp.d_beta.ptr,
                    imp.d_X.ptr, d_Acc_ext.ptr, d_Q.ptr, d_Res.ptr, d_Z.ptr, d_Y.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaDeviceSynchronize());

                const size_t chunk_elems = static_cast<size_t>(u_cnt) * t_cnt * D;
                if (t_cnt == T) {
                    const size_t dst_off = static_cast<size_t>(u_off) * T * D;
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        bus.Q_lin.data() + dst_off, d_Q.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        bus.Res_lin.data() + dst_off, d_Res.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        bus.Z_lin.data() + dst_off, d_Z.ptr, chunk_elems * sizeof(int64_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        bus.Y_lin.data() + dst_off, d_Y.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                } else {
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        h_acc.data(),
                        d_Acc_ext.ptr + static_cast<size_t>(u_off) * t_cnt * D,
                        chunk_elems * sizeof(int64_t),
                        cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        h_q.data(), d_Q.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        h_res.data(), d_Res.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        h_z.data(), d_Z.ptr, chunk_elems * sizeof(int64_t), cudaMemcpyDeviceToHost));
                    AZKP_CUDA_CHECK(cudaMemcpy(
                        h_y.data(), d_Y.ptr, chunk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));

                    const size_t row_elems = static_cast<size_t>(t_cnt) * D;
                    for (uint32_t ul = 0U; ul < u_cnt; ++ul) {
                        const size_t src_off = static_cast<size_t>(ul) * row_elems;
                        const size_t dst_off = (static_cast<size_t>(u_off + ul) * T + t_off) * D;
                        std::memcpy(bus.Acc_lin.data() + dst_off, h_acc.data() + src_off, row_elems * sizeof(int64_t));
                        std::memcpy(bus.Q_lin.data() + dst_off, h_q.data() + src_off, row_elems * sizeof(int32_t));
                        std::memcpy(bus.Res_lin.data() + dst_off, h_res.data() + src_off, row_elems * sizeof(int32_t));
                        std::memcpy(bus.Z_lin.data() + dst_off, h_z.data() + src_off, row_elems * sizeof(int64_t));
                        std::memcpy(bus.Y_lin.data() + dst_off, h_y.data() + src_off, row_elems * sizeof(int32_t));
                    }
                }
            }
        }
    }

    // Constant-Work Full-Container Pool 3A: RMSNorm (slot & group tiled, < 0.5 GiB VRAM)
    {
        const size_t norm_td = static_cast<size_t>(tier.B_norm) * T * D;
        const size_t norm_t  = static_cast<size_t>(tier.B_norm) * T;
        const size_t grp_t   = static_cast<size_t>(tier.G_norm) * T;
        const size_t grp_ext = static_cast<size_t>(tier.G_norm + NORM_GRP_SINK_BUCKETS) * T;

        bus.U_norm.resize(norm_td);
        bus.U_eff.resize(norm_td);
        bus.sigma_part.resize(norm_t);
        bus.Sigma_grp.resize(grp_t);
        bus.sigma_grp.resize(grp_t);
        bus.h_half.resize(grp_t);
        bus.b_odd.resize(grp_t);
        bus.r_inv.resize(grp_t);
        bus.rem_inv.resize(grp_t);
        bus.r_slot.resize(norm_t);
        bus.N_mid.resize(norm_td);
        bus.Y_norm.resize(norm_td);

        const size_t slot_bytes = static_cast<size_t>(T) * D * 8ULL + static_cast<size_t>(T) * 8ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (128ULL << 20) / std::max<size_t>(slot_bytes, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_norm)));

        DeviceBuf<uint64_t> d_Sg_ext;
        d_Sg_ext.alloc(grp_ext);
        const uint32_t grp_ext_blocks = static_cast<uint32_t>((grp_ext + 255ULL) / 256ULL);
        kernel_dense_norm_init_grp<<<grp_ext_blocks, 256>>>(tier.G_norm, T, imp.d_eps_scaled.ptr, d_Sg_ext.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());

        {
            DeviceBuf<int32_t>  d_Un, d_Ue;
            DeviceBuf<uint64_t> d_sp;
            d_Un.alloc(static_cast<size_t>(u_batch) * T * D);
            d_Ue.alloc(static_cast<size_t>(u_batch) * T * D);
            d_sp.alloc(static_cast<size_t>(u_batch) * T);

            for (uint32_t u_off = 0U; u_off < tier.B_norm; u_off += u_batch) {
                const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_norm - u_off);
                kernel_dense_norm_slot_part<<<dim3(T, u_cnt), D>>>(
                    u_off, u_cnt, tier.B_norm, tier.G_norm, T, D, imp.d_is_real_norm.ptr, imp.d_src_norm.ptr,
                    imp.d_grp_id.ptr, imp.d_valid_norm_col.ptr,
                    imp.d_X.ptr, d_Un.ptr, d_Ue.ptr, d_sp.ptr, d_Sg_ext.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaDeviceSynchronize());

                const size_t cnt_td = static_cast<size_t>(u_cnt) * T * D;
                const size_t cnt_t  = static_cast<size_t>(u_cnt) * T;
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.U_norm.data() + static_cast<size_t>(u_off) * T * D,
                    d_Un.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.U_eff.data() + static_cast<size_t>(u_off) * T * D,
                    d_Ue.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.sigma_part.data() + static_cast<size_t>(u_off) * T,
                    d_sp.ptr, cnt_t * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            }
        }

        AZKP_CUDA_CHECK(cudaMemcpy(
            bus.Sigma_grp.data(), d_Sg_ext.ptr, grp_t * sizeof(uint64_t), cudaMemcpyDeviceToHost));

        DeviceBuf<uint64_t> d_ri;
        d_ri.alloc(grp_t);
        {
            const size_t grp_bytes = static_cast<size_t>(T) * 32ULL;
            const uint32_t g_batch = static_cast<uint32_t>(std::clamp<size_t>(
                (128ULL << 20) / std::max<size_t>(grp_bytes, 1ULL),
                1ULL,
                static_cast<size_t>(tier.G_norm)));
            DeviceBuf<uint64_t> d_sg, d_hh, d_bo, d_remi;
            d_sg.alloc(static_cast<size_t>(g_batch) * T);
            d_hh.alloc(static_cast<size_t>(g_batch) * T);
            d_bo.alloc(static_cast<size_t>(g_batch) * T);
            d_remi.alloc(static_cast<size_t>(g_batch) * T);

            for (uint32_t g_off = 0U; g_off < tier.G_norm; g_off += g_batch) {
                const uint32_t g_cnt = std::min<uint32_t>(g_batch, tier.G_norm - g_off);
                const size_t cnt_gt = static_cast<size_t>(g_cnt) * T;
                const uint32_t grp_blocks = static_cast<uint32_t>((cnt_gt + 255ULL) / 256ULL);
                kernel_dense_norm_grp_inv<<<grp_blocks, 256>>>(
                    g_off, g_cnt, tier.G_norm, T, imp.d_num_scale.ptr, d_Sg_ext.ptr,
                    d_sg.ptr, d_hh.ptr, d_bo.ptr, d_ri.ptr, d_remi.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaDeviceSynchronize());

                const size_t off_gt = static_cast<size_t>(g_off) * T;
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.sigma_grp.data() + off_gt, d_sg.ptr, cnt_gt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.h_half.data() + off_gt, d_hh.ptr, cnt_gt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.b_odd.data() + off_gt, d_bo.ptr, cnt_gt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.rem_inv.data() + off_gt, d_remi.ptr, cnt_gt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            }
        }
        d_Sg_ext.free();
        AZKP_CUDA_CHECK(cudaMemcpy(
            bus.r_inv.data(), d_ri.ptr, grp_t * sizeof(uint64_t), cudaMemcpyDeviceToHost));

        {
            DeviceBuf<uint64_t> d_rs;
            DeviceBuf<int32_t>  d_Nm, d_Yn;
            d_rs.alloc(static_cast<size_t>(u_batch) * T);
            d_Nm.alloc(static_cast<size_t>(u_batch) * T * D);
            d_Yn.alloc(static_cast<size_t>(u_batch) * T * D);

            for (uint32_t u_off = 0U; u_off < tier.B_norm; u_off += u_batch) {
                const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_norm - u_off);
                kernel_dense_norm_slot_out<<<dim3(T, u_cnt), D>>>(
                    u_off, u_cnt, tier.B_norm, T, D, imp.d_src_norm.ptr, imp.d_grp_id.ptr,
                    imp.d_valid_norm_col.ptr, imp.d_gamma.ptr, imp.d_X.ptr,
                    d_ri.ptr, d_rs.ptr, d_Nm.ptr, d_Yn.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaDeviceSynchronize());

                const size_t cnt_td = static_cast<size_t>(u_cnt) * T * D;
                const size_t cnt_t  = static_cast<size_t>(u_cnt) * T;
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.r_slot.data() + static_cast<size_t>(u_off) * T,
                    d_rs.ptr, cnt_t * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.N_mid.data() + static_cast<size_t>(u_off) * T * D,
                    d_Nm.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
                AZKP_CUDA_CHECK(cudaMemcpy(
                    bus.Y_norm.data() + static_cast<size_t>(u_off) * T * D,
                    d_Yn.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
        }
    }

    // Constant-Work Full-Container Pool 3B: RoPE (slot-tiled <= 256 MiB VRAM)
    {
        const uint32_t half = D / 2U;
        const size_t rope_td = static_cast<size_t>(tier.B_rope) * T * D;
        const size_t rope_h  = static_cast<size_t>(tier.B_rope) * T * half;
        bus.U_rope.resize(rope_td);
        bus.q_rot.resize(rope_h);
        bus.phi_rot.resize(rope_h);
        bus.lo_rot.resize(rope_h);
        bus.c_raw.resize(rope_h);
        bus.s_raw.resize(rope_h);
        bus.c_rot.resize(rope_h);
        bus.s_rot.resize(rope_h);
        bus.Y_rope.resize(rope_td);

        const size_t bytes_per_rope = static_cast<size_t>(T) * D * 8ULL + static_cast<size_t>(T) * half * 28ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (256ULL << 20) / std::max<size_t>(bytes_per_rope, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_rope)));

        DeviceBuf<int32_t>  d_Ur, d_cr, d_sr, d_crot, d_srot, d_Yr;
        DeviceBuf<uint32_t> d_qr, d_pr, d_lr;
        const size_t chunk_td_cap = static_cast<size_t>(u_batch) * T * D;
        const size_t chunk_h_cap  = static_cast<size_t>(u_batch) * T * half;
        d_Ur.alloc(chunk_td_cap); d_Yr.alloc(chunk_td_cap);
        d_qr.alloc(chunk_h_cap); d_pr.alloc(chunk_h_cap); d_lr.alloc(chunk_h_cap);
        d_cr.alloc(chunk_h_cap); d_sr.alloc(chunk_h_cap); d_crot.alloc(chunk_h_cap); d_srot.alloc(chunk_h_cap);

        for (uint32_t u_off = 0U; u_off < tier.B_rope; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_rope - u_off);
            kernel_dense_rope_witness<<<dim3(T, u_cnt), half>>>(
                u_off, u_cnt, tier.B_rope, T, D, imp.d_src_rope.ptr, imp.d_rope_amp.ptr, imp.d_Omega.ptr,
                imp.d_cos_lut.ptr, imp.d_sin_lut.ptr, imp.d_X.ptr,
                d_Ur.ptr, d_qr.ptr, d_pr.ptr, d_lr.ptr, d_cr.ptr, d_sr.ptr, d_crot.ptr, d_srot.ptr, d_Yr.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());
            AZKP_CUDA_CHECK(cudaDeviceSynchronize());

            const size_t off_td = static_cast<size_t>(u_off) * T * D;
            const size_t off_h  = static_cast<size_t>(u_off) * T * half;
            const size_t cnt_td = static_cast<size_t>(u_cnt) * T * D;
            const size_t cnt_h  = static_cast<size_t>(u_cnt) * T * half;
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.U_rope.data() + off_td, d_Ur.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.q_rot.data() + off_h, d_qr.ptr, cnt_h * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.phi_rot.data() + off_h, d_pr.ptr, cnt_h * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.lo_rot.data() + off_h, d_lr.ptr, cnt_h * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.c_raw.data() + off_h, d_cr.ptr, cnt_h * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.s_raw.data() + off_h, d_sr.ptr, cnt_h * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.c_rot.data() + off_h, d_crot.ptr, cnt_h * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.s_rot.data() + off_h, d_srot.ptr, cnt_h * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Y_rope.data() + off_td, d_Yr.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    }

    // Constant-Work Full-Container Pool 3C: SwiGLU (slot-tiled <= 256 MiB VRAM)
    {
        const size_t swi_td = static_cast<size_t>(tier.B_swiglu) * T * D;
        bus.U_gate.resize(swi_td);
        bus.V_up.resize(swi_td);
        bus.S_silu.resize(swi_td);
        bus.Y_swiglu.resize(swi_td);

        const size_t bytes_per_swi = static_cast<size_t>(T) * D * 16ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (256ULL << 20) / std::max<size_t>(bytes_per_swi, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_swiglu)));

        DeviceBuf<int32_t> d_Ug, d_Vu, d_Ss, d_Ys;
        const size_t chunk_cap = static_cast<size_t>(u_batch) * T * D;
        d_Ug.alloc(chunk_cap); d_Vu.alloc(chunk_cap); d_Ss.alloc(chunk_cap); d_Ys.alloc(chunk_cap);

        for (uint32_t u_off = 0U; u_off < tier.B_swiglu; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_swiglu - u_off);
            kernel_dense_swiglu_witness<<<dim3(T, u_cnt), D>>>(
                u_off, u_cnt, tier.B_swiglu, T, D, imp.d_src_gate.ptr, imp.d_src_up.ptr, imp.d_silu_lut.ptr,
                imp.d_X.ptr, d_Ug.ptr, d_Vu.ptr, d_Ss.ptr, d_Ys.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());
            AZKP_CUDA_CHECK(cudaDeviceSynchronize());

            const size_t off_td = static_cast<size_t>(u_off) * T * D;
            const size_t cnt_td = static_cast<size_t>(u_cnt) * T * D;
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.U_gate.data() + off_td, d_Ug.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.V_up.data() + off_td, d_Vu.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.S_silu.data() + off_td, d_Ss.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Y_swiglu.data() + off_td, d_Ys.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    }

    // Constant-Work Full-Container Pool 4: AttentionPool (head-tiled <= 256 MiB VRAM across ALL B_attn heads)
    {
        const size_t attn_td = static_cast<size_t>(tier.B_attn) * T * D;
        const size_t attn_tt = static_cast<size_t>(tier.B_attn) * T * T;
        const size_t attn_t  = static_cast<size_t>(tier.B_attn) * T;

        bus.Q_attn.resize(attn_td);
        bus.K_attn.resize(attn_td);
        bus.V_attn.resize(attn_td);
        bus.Q_hat.resize(attn_td);
        bus.M_win.resize(attn_tt);
        bus.b_out.resize(attn_tt);
        bus.d_in.resize(attn_tt);
        bus.d_out.resize(attn_tt);
        bus.S_qk.resize(attn_tt);
        bus.r_qk.resize(attn_tt);
        bus.m_max.resize(attn_t);
        bus.j_peak.resize(attn_t);
        bus.u_diff.resize(attn_tt);
        bus.b_big.resize(attn_tt);
        bus.u_idx.resize(attn_tt);
        bus.d_big.resize(attn_tt);
        bus.raw_exp.resize(attn_tt);
        bus.m_keep.resize(attn_tt);
        bus.E_attn.resize(attn_tt);
        bus.Z_attn.resize(attn_t);
        bus.Acc_attn.resize(attn_td);
        bus.O_attn.resize(attn_td);
        bus.rem_attn.resize(attn_td);

        const size_t bytes_per_head =
            static_cast<size_t>(T) * T * 68ULL +
            static_cast<size_t>(T) * D * 36ULL +
            static_cast<size_t>(T) * 20ULL;
        const uint32_t h_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (256ULL << 20) / std::max<size_t>(bytes_per_head, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_attn)));

        const size_t chunk_td_cap = static_cast<size_t>(h_batch) * T * D;
        const size_t chunk_tt_cap = static_cast<size_t>(h_batch) * T * T;
        const size_t chunk_t_cap  = static_cast<size_t>(h_batch) * T;

        DeviceBuf<int32_t>  d_Qa, d_Ka, d_Va, d_Qh, d_Oa;
        DeviceBuf<uint32_t> d_Mw, d_bo, d_di, d_do, d_jp, d_bb, d_ui, d_re, d_mk, d_Ea;
        DeviceBuf<int64_t>  d_Sqk, d_rqk, d_mm, d_ud, d_db, d_Za, d_Acca;
        DeviceBuf<uint64_t> d_rema;
        d_Qa.alloc(chunk_td_cap); d_Ka.alloc(chunk_td_cap); d_Va.alloc(chunk_td_cap);
        d_Qh.alloc(chunk_td_cap); d_Oa.alloc(chunk_td_cap);
        d_Acca.alloc(chunk_td_cap); d_rema.alloc(chunk_td_cap);
        d_Mw.alloc(chunk_tt_cap); d_bo.alloc(chunk_tt_cap); d_di.alloc(chunk_tt_cap); d_do.alloc(chunk_tt_cap);
        d_Sqk.alloc(chunk_tt_cap); d_rqk.alloc(chunk_tt_cap); d_ud.alloc(chunk_tt_cap); d_bb.alloc(chunk_tt_cap);
        d_ui.alloc(chunk_tt_cap); d_db.alloc(chunk_tt_cap); d_re.alloc(chunk_tt_cap);
        d_mk.alloc(chunk_tt_cap); d_Ea.alloc(chunk_tt_cap);
        d_mm.alloc(chunk_t_cap); d_jp.alloc(chunk_t_cap); d_Za.alloc(chunk_t_cap);

        for (uint32_t h_off = 0U; h_off < tier.B_attn; h_off += h_batch) {
            const uint32_t h_cnt = std::min<uint32_t>(h_batch, tier.B_attn - h_off);
            kernel_dense_attn_witness<<<dim3(T, h_cnt), D>>>(
                h_off, h_cnt, tier.B_attn, T, D, imp.d_src_Q.ptr, imp.d_src_K.ptr, imp.d_src_V.ptr,
                imp.d_q_scale.ptr, imp.d_W_swa.ptr, imp.d_exp18_lut.ptr, imp.d_X.ptr,
                d_Qa.ptr, d_Ka.ptr, d_Va.ptr, d_Qh.ptr,
                d_Mw.ptr, d_bo.ptr, d_di.ptr, d_do.ptr, d_Sqk.ptr, d_rqk.ptr,
                d_mm.ptr, d_jp.ptr, d_ud.ptr, d_bb.ptr, d_ui.ptr, d_db.ptr,
                d_re.ptr, d_mk.ptr, d_Ea.ptr, d_Za.ptr, d_Acca.ptr, d_Oa.ptr, d_rema.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());
            AZKP_CUDA_CHECK(cudaDeviceSynchronize());

            const size_t off_td = static_cast<size_t>(h_off) * T * D;
            const size_t off_tt = static_cast<size_t>(h_off) * T * T;
            const size_t off_t  = static_cast<size_t>(h_off) * T;
            const size_t cnt_td = static_cast<size_t>(h_cnt) * T * D;
            const size_t cnt_tt = static_cast<size_t>(h_cnt) * T * T;
            const size_t cnt_t  = static_cast<size_t>(h_cnt) * T;

            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Q_attn.data() + off_td, d_Qa.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.K_attn.data() + off_td, d_Ka.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.V_attn.data() + off_td, d_Va.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Q_hat.data() + off_td, d_Qh.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.M_win.data() + off_tt, d_Mw.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.b_out.data() + off_tt, d_bo.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.d_in.data() + off_tt, d_di.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.d_out.data() + off_tt, d_do.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.S_qk.data() + off_tt, d_Sqk.ptr, cnt_tt * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.r_qk.data() + off_tt, d_rqk.ptr, cnt_tt * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.m_max.data() + off_t, d_mm.ptr, cnt_t * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.j_peak.data() + off_t, d_jp.ptr, cnt_t * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.u_diff.data() + off_tt, d_ud.ptr, cnt_tt * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.b_big.data() + off_tt, d_bb.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.u_idx.data() + off_tt, d_ui.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.d_big.data() + off_tt, d_db.ptr, cnt_tt * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.raw_exp.data() + off_tt, d_re.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.m_keep.data() + off_tt, d_mk.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.E_attn.data() + off_tt, d_Ea.ptr, cnt_tt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Z_attn.data() + off_t, d_Za.ptr, cnt_t * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.Acc_attn.data() + off_td, d_Acca.ptr, cnt_td * sizeof(int64_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.O_attn.data() + off_td, d_Oa.ptr, cnt_td * sizeof(int32_t), cudaMemcpyDeviceToHost));
            AZKP_CUDA_CHECK(cudaMemcpy(
                bus.rem_attn.data() + off_td, d_rema.ptr, cnt_td * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        }
    }

    return bus;
}

void CudaVmEngine::test_imma_gemm_exact(
    const int32_t* A_int24_row_major,
    const uint8_t* B_int20_packed3_rm,
    int64_t* C_out_i64,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    if (M == 0U || N == 0U) {
        return;
    }
    if (K == 0U) {
        std::memset(C_out_i64, 0, static_cast<size_t>(M) * N * sizeof(int64_t));
        return;
    }
    if (!cuda_vm_available()) {
        throw std::runtime_error("No CUDA device available for test_imma_gemm_exact");
    }
    DeviceBuf<int32_t> dA;
    DeviceBuf<uint8_t> dB;
    DeviceBuf<int64_t> dC;
    dA.upload_raw(A_int24_row_major, static_cast<size_t>(M) * K);
    dB.upload_raw(B_int20_packed3_rm, static_cast<size_t>(K) * N * 3ULL);
    dC.alloc(static_cast<size_t>(M) * N);
    dC.zero();

    const uint32_t gx = (N + 7U) / 8U;
    const uint32_t gy = std::min<uint32_t>((M + 15U) / 16U, 65535U);
    dim3 grid(gx, gy);
    kernel_imma_gemm_3x3_test<<<grid, 32>>>(dA.ptr, dB.ptr, dC.ptr, M, N, K);
    AZKP_CUDA_CHECK(cudaGetLastError());
    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    AZKP_CUDA_CHECK(cudaMemcpy(C_out_i64, dC.ptr, static_cast<size_t>(M) * N * sizeof(int64_t), cudaMemcpyDeviceToHost));
}

}  // namespace archzkp
