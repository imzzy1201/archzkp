#include "archzkp/pcs/pcs.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp::cuda {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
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

// ============================================================================
// Hopper (sm_90a) 7-Round 32-bit BLAKE3-256 Device Primitives (0 B Spills)
// ============================================================================

__device__ __constant__ uint32_t kPcsBlake3Iv[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

constexpr uint32_t kB3FlagChunkStart = 1U << 0;
constexpr uint32_t kB3FlagChunkEnd   = 1U << 1;
constexpr uint32_t kB3FlagParent     = 1U << 2;
constexpr uint32_t kB3FlagRoot       = 1U << 3;
constexpr uint32_t kB3FlagKeyed      = 1U << 4;
constexpr uint32_t kB3FlagKeyedRoot  = kB3FlagKeyed | kB3FlagChunkStart | kB3FlagChunkEnd | kB3FlagRoot;

constexpr uint32_t kMaxB3StackDepth = 14U;  // Supports up to 2^14 = 16,384 chunks (16 MiB / leaf)

__device__ __forceinline__ uint32_t dev_rotr32(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ void dev_b3_g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                         uint32_t mx, uint32_t my) {
    a = a + b + mx;
    d = dev_rotr32(d ^ a, 16U);
    c = c + d;
    b = dev_rotr32(b ^ c, 12U);
    a = a + b + my;
    d = dev_rotr32(d ^ a, 8U);
    c = c + d;
    b = dev_rotr32(b ^ c, 7U);
}

#define PCS_B3_ROUND(s, m, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15) \
    do {                                                                                           \
        dev_b3_g(s[0], s[4], s[8],  s[12], m[i0],  m[i1]);                                         \
        dev_b3_g(s[1], s[5], s[9],  s[13], m[i2],  m[i3]);                                         \
        dev_b3_g(s[2], s[6], s[10], s[14], m[i4],  m[i5]);                                         \
        dev_b3_g(s[3], s[7], s[11], s[15], m[i6],  m[i7]);                                         \
        dev_b3_g(s[0], s[5], s[10], s[15], m[i8],  m[i9]);                                         \
        dev_b3_g(s[1], s[6], s[11], s[12], m[i10], m[i11]);                                        \
        dev_b3_g(s[2], s[7], s[8],  s[13], m[i12], m[i13]);                                        \
        dev_b3_g(s[3], s[4], s[9],  s[14], m[i14], m[i15]);                                        \
    } while (0)

__device__ __forceinline__ void dev_blake3_compress_in_place(uint32_t cv[8],
                                                             const uint32_t m[16],
                                                             uint64_t counter,
                                                             uint32_t block_len,
                                                             uint32_t flags) {
    uint32_t s[16];
    s[0] = cv[0];
    s[1] = cv[1];
    s[2] = cv[2];
    s[3] = cv[3];
    s[4] = cv[4];
    s[5] = cv[5];
    s[6] = cv[6];
    s[7] = cv[7];
    s[8] = kPcsBlake3Iv[0];
    s[9] = kPcsBlake3Iv[1];
    s[10] = kPcsBlake3Iv[2];
    s[11] = kPcsBlake3Iv[3];
    s[12] = static_cast<uint32_t>(counter);
    s[13] = static_cast<uint32_t>(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    PCS_B3_ROUND(s, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    PCS_B3_ROUND(s, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    PCS_B3_ROUND(s, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    PCS_B3_ROUND(s, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    PCS_B3_ROUND(s, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    PCS_B3_ROUND(s, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    PCS_B3_ROUND(s, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    cv[0] = s[0] ^ s[8];
    cv[1] = s[1] ^ s[9];
    cv[2] = s[2] ^ s[10];
    cv[3] = s[3] ^ s[11];
    cv[4] = s[4] ^ s[12];
    cv[5] = s[5] ^ s[13];
    cv[6] = s[6] ^ s[14];
    cv[7] = s[7] ^ s[15];
}

__device__ __forceinline__ void dev_blake3_compress_xof(const uint32_t cv[8],
                                                        const uint32_t m[16],
                                                        uint64_t counter,
                                                        uint32_t block_len,
                                                        uint32_t flags,
                                                        uint32_t out[16]) {
    uint32_t s[16];
    s[0] = cv[0];
    s[1] = cv[1];
    s[2] = cv[2];
    s[3] = cv[3];
    s[4] = cv[4];
    s[5] = cv[5];
    s[6] = cv[6];
    s[7] = cv[7];
    s[8] = kPcsBlake3Iv[0];
    s[9] = kPcsBlake3Iv[1];
    s[10] = kPcsBlake3Iv[2];
    s[11] = kPcsBlake3Iv[3];
    s[12] = static_cast<uint32_t>(counter);
    s[13] = static_cast<uint32_t>(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    PCS_B3_ROUND(s, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    PCS_B3_ROUND(s, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    PCS_B3_ROUND(s, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    PCS_B3_ROUND(s, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    PCS_B3_ROUND(s, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    PCS_B3_ROUND(s, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    PCS_B3_ROUND(s, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    out[0]  = s[0] ^ s[8];
    out[1]  = s[1] ^ s[9];
    out[2]  = s[2] ^ s[10];
    out[3]  = s[3] ^ s[11];
    out[4]  = s[4] ^ s[12];
    out[5]  = s[5] ^ s[13];
    out[6]  = s[6] ^ s[14];
    out[7]  = s[7] ^ s[15];
    out[8]  = s[8] ^ cv[0];
    out[9]  = s[9] ^ cv[1];
    out[10] = s[10] ^ cv[2];
    out[11] = s[11] ^ cv[3];
    out[12] = s[12] ^ cv[4];
    out[13] = s[13] ^ cv[5];
    out[14] = s[14] ^ cv[6];
    out[15] = s[15] ^ cv[7];
}

#undef PCS_B3_ROUND

__device__ __forceinline__ void dev_init_b3_cv(uint32_t cv[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        cv[i] = kPcsBlake3Iv[i];
    }
}

__device__ __forceinline__ void dev_load_cv_u32(const uint32_t* ptr, uint32_t dst[8]) {
    const uint4* v = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = v[0];
    const uint4 b = v[1];
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
}

__device__ __forceinline__ void dev_store_cv_u32(uint32_t* ptr, const uint32_t src[8]) {
    uint4* v = reinterpret_cast<uint4*>(ptr);
    v[0] = make_uint4(src[0], src[1], src[2], src[3]);
    v[1] = make_uint4(src[4], src[5], src[6], src[7]);
}

inline uint32_t host_popcount_u64(uint64_t x) noexcept {
    uint32_t cnt = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++cnt;
    }
    return cnt;
}

inline uint32_t compute_blake3_state_slots(uint64_t total_leaf_bytes) noexcept {
    if (total_leaf_bytes <= 1024ULL) return 1U;
    const uint64_t total_chunks = (total_leaf_bytes + 1023ULL) >> 10U;
    uint32_t depth = 0U;
    uint64_t tmp = total_chunks - 1ULL;
    while (tmp > 0ULL) {
        ++depth;
        tmp >>= 1U;
    }
    return depth + 1U;  // slot 0: in-progress chunk CV, slots 1..depth: CV stack
}

inline uint64_t dynamic_gpu_chunk_bytes(uint64_t base_bytes,
                                        uint64_t large_bytes,
                                        uint64_t min_free_for_large) noexcept {
    const size_t free_vram = cuda_query_free_vram_bytes();
    return (free_vram >= min_free_for_large) ? large_bytes : base_bytes;
}

// Auxiliary tree leaf hashing ("AZKPAX2", BLAKE3-256).
// kMultiChunkLeaf == false handles num_rows <= 40 (<= 1008 B, 1 chunk, 0 B SMEM, 0 B spills — covers 100% of B0/B1 & 16x Code-Switch).
// kMultiChunkLeaf == true handles arbitrary num_rows up to 699k via conflict-free SMEM CV stack (0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_aux_tree_leaves_ext_kernel(uint32_t tree_tag,
                                                uint32_t num_rows,
                                                uint64_t full_n_code,
                                                uint64_t col_off,
                                                uint64_t col_cnt,
                                                uint64_t cw_row_stride,
                                                const ExtField* __restrict__ cw,
                                                const uint8_t* __restrict__ salts_stripe,
                                                uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;

    const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
    const uint64_t w0 = 0x325841504B5A4100ULL;  // 0x00 || "AZKPAX2" LE64
    const uint64_t w1 = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
    const uint64_t w2 = full_n_code;
    const uint64_t w3 = global_col;
    const uint64_t w4 = salt_w[0];
    const uint64_t w5 = salt_w[1];

    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);
    auto load_aux_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (wi == 0ULL) return w0;
        if (wi == 1ULL) return w1;
        if (wi == 2ULL) return w2;
        if (wi == 3ULL) return w3;
        if (wi == 4ULL) return w4;
        if (wi == 5ULL) return w5;
        const uint64_t rel = wi - 6ULL;
        const uint64_t r = rel / 3ULL;
        const uint32_t c = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = cw[r * cw_row_stride + local_col];
        return (c == 0U) ? e.c0.v : ((c == 1U) ? e.c1.v : e.c2.v);
    };

    uint32_t cv[8];
    dev_init_b3_cv(cv);
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_aux_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }
        const bool is_final = (base + 8ULL >= total_words);
        const uint32_t blk_bytes = static_cast<uint32_t>((is_final ? (total_words - base) : 8ULL) * 8ULL);
        const bool is_chunk_end = is_final || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, blk_bytes, bflags);

        if (!is_final) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if constexpr (kMultiChunkLeaf) {
        while (cv_stack_len > 0U) {
            --cv_stack_len;
            uint32_t pm[16];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                pm[w + 8] = cv[w];
                cv[w]     = kPcsBlake3Iv[w];
            }
            const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
            dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
        }
    }

    dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
}

// Streaming Master Tree Fp leaf hashing ("AZKPLF2", exact BLAKE3-256 binary chunk-CV tree, 0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_master_leaves_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint64_t full_n_code,
                                                   uint64_t col_off,
                                                   uint64_t col_cnt,
                                                   uint64_t cw_row_stride,
                                                   bool state_uses_local_col,
                                                   uint64_t state_stride_cols,
                                                   bool pmask_is_striped,
                                                   uint64_t zk_mask,
                                                   bool has_pmask,
                                                   uint64_t chunk_rows,
                                                   bool is_first,
                                                   bool is_last,
                                                   uint64_t prev_bytes,
                                                   const Fp* __restrict__ chunk_cw,
                                                   const ExtField* __restrict__ pmask_cw,
                                                   const uint8_t* __restrict__ salts_stripe,
                                                   uint32_t* __restrict__ state_cv,
                                                   uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
        if (block_in_chunk > 0U) {
            dev_load_cv_u32(state_cv + state_col * 8ULL, cv);
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                dev_load_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] = tmp[w];
                }
            }
        }
    }

    const uint64_t total_words = hdr_words + chunk_rows;
    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint64_t w64[8];
        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;

        if (is_first && base == 0ULL) {
            const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
            w64[0] = 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            w64[1] = static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            w64[2] = m_rows;
            w64[3] = k_msg;
            w64[4] = full_n_code;
            w64[5] = global_col;
            w64[6] = salt_w[0];
            w64[7] = salt_w[1];
        } else if (is_first && has_pmask && base == 8ULL) {
            const ExtField pm = pmask_is_striped ? pmask_cw[local_col] : pmask_cw[global_col & zk_mask];
            w64[0] = pm.c0.v;
            w64[1] = pm.c1.v;
            w64[2] = pm.c2.v;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const uint64_t r = static_cast<uint64_t>(k);
                w64[3 + k] = (r < chunk_rows) ? chunk_cw[r * cw_row_stride + local_col].v : 0ULL;
            }
        } else {
            const uint64_t r_base = base - hdr_words;
            if (!is_end || blk_words == 8ULL) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    w64[k] = chunk_cw[(r_base + static_cast<uint64_t>(k)) * cw_row_stride + local_col].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    w64[k] = (ku < blk_words)
                                 ? chunk_cw[(r_base + ku) * cw_row_stride + local_col].v
                                 : 0ULL;
                }
            }
        }

        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[2 * k]     = static_cast<uint32_t>(w64[k]);
            m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
        }

        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kMultiChunkLeaf) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            dev_store_cv_u32(state_cv + state_col * 8ULL, cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tmp[w] = s_cv_stack[s][w][threadIdx.x];
                }
                dev_store_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
            }
        }
    }
}

// Streaming Master Tree ExtField leaf hashing ("AZKPLF2", exact BLAKE3-256 binary chunk-CV tree, 0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_master_leaves_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint64_t full_n_code,
                                                    uint64_t col_off,
                                                    uint64_t col_cnt,
                                                    uint64_t cw_row_stride,
                                                    bool state_uses_local_col,
                                                    uint64_t state_stride_cols,
                                                    bool pmask_is_striped,
                                                    uint64_t zk_mask,
                                                    bool has_pmask,
                                                    uint64_t chunk_rows,
                                                    bool is_first,
                                                    bool is_last,
                                                    uint64_t prev_bytes,
                                                    const ExtField* __restrict__ chunk_cw,
                                                    const ExtField* __restrict__ pmask_cw,
                                                    const uint8_t* __restrict__ salts_stripe,
                                                    uint32_t* __restrict__ state_cv,
                                                    uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    uint64_t pm_c0 = 0ULL, pm_c1 = 0ULL, pm_c2 = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
        salt_lo = salt_w[0];
        salt_hi = salt_w[1];
        if (has_pmask) {
            const ExtField pm = pmask_is_striped ? pmask_cw[local_col] : pmask_cw[global_col & zk_mask];
            pm_c0 = pm.c0.v;
            pm_c1 = pm.c1.v;
            pm_c2 = pm.c2.v;
        }
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
        if (block_in_chunk > 0U) {
            dev_load_cv_u32(state_cv + state_col * 8ULL, cv);
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                dev_load_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] = tmp[w];
                }
            }
        }
    }

    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;
    auto load_ext_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (is_first && wi < hdr_words) {
            if (wi == 0ULL) return 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            if (wi == 1ULL) return static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            if (wi == 2ULL) return m_rows;
            if (wi == 3ULL) return k_msg;
            if (wi == 4ULL) return full_n_code;
            if (wi == 5ULL) return global_col;
            if (wi == 6ULL) return salt_lo;
            if (wi == 7ULL) return salt_hi;
            if (wi == 8ULL) return pm_c0;
            if (wi == 9ULL) return pm_c1;
            return pm_c2;
        }
        const uint64_t rel = wi - hdr_words;
        const uint64_t r = rel / 3ULL;
        const uint32_t c = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = chunk_cw[r * cw_row_stride + local_col];
        return (c == 0U) ? e.c0.v : ((c == 1U) ? e.c1.v : e.c2.v);
    };

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_ext_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }

        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;
        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kMultiChunkLeaf) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            dev_store_cv_u32(state_cv + state_col * 8ULL, cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tmp[w] = s_cv_stack[s][w][threadIdx.x];
                }
                dev_store_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
            }
        }
    }
}

__global__ void combine_rows_accum_fp_kernel(const Fp* __restrict__ coeffs,
                                             size_t chunk_rows,
                                             size_t k_msg,
                                             const ExtField* __restrict__ w_chunk,
                                             ExtField* __restrict__ accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    detail::WideAcc a0{}, a1{}, a2{};
    for (size_t r = 0; r < chunk_rows; ++r) {
        const uint64_t v = coeffs[r * k_msg + c].v;
        const ExtField w = w_chunk[r];
        a0.add_mul(w.c0.v, v);
        a1.add_mul(w.c1.v, v);
        a2.add_mul(w.c2.v, v);
    }
    ExtField acc = accum_out[c];
    acc.c0 += Fp::from_raw_unchecked(a0.reduce_raw());
    acc.c1 += Fp::from_raw_unchecked(a1.reduce_raw());
    acc.c2 += Fp::from_raw_unchecked(a2.reduce_raw());
    accum_out[c] = acc;
}

__global__ void combine_rows_accum_ext_kernel(const ExtField* __restrict__ coeffs,
                                              size_t chunk_rows,
                                              size_t k_msg,
                                              const ExtField* __restrict__ w_chunk,
                                              ExtField* __restrict__ accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    ExtField acc = accum_out[c];
    for (size_t r = 0; r < chunk_rows; ++r) {
        acc += w_chunk[r] * coeffs[r * k_msg + c];
    }
    accum_out[c] = acc;
}

// ============================================================================
// Keyed BLAKE3-256 / BLAKE3-XOF-512 PRF Helpers & Kernels (0 B register spills!)
// ============================================================================

struct KeyedBlake3Init {
    uint32_t k[8];
};

inline KeyedBlake3Init make_keyed_blake3_init(const Seed256& seed) noexcept {
    KeyedBlake3Init out{};
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = seed.data() + 4 * i;
        out.k[i] = static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) |
                   (static_cast<uint32_t>(p[3]) << 24);
    }
    return out;
}

__device__ __forceinline__ Fp dev_reduce_512_u32_mod_p(const uint32_t w[16]) {
    constexpr Fp eps = Fp::from_raw_unchecked(GOLDILOCKS_EPS);
    auto w64 = [&](int k) -> uint64_t {
        return static_cast<uint64_t>(w[2 * k]) | (static_cast<uint64_t>(w[2 * k + 1]) << 32);
    };
    Fp acc = Fp(w64(7));
    acc = acc * eps + Fp(w64(6));
    acc = acc * eps + Fp(w64(5));
    acc = acc * eps + Fp(w64(4));
    acc = acc * eps + Fp(w64(3));
    acc = acc * eps + Fp(w64(2));
    acc = acc * eps + Fp(w64(1));
    acc = acc * eps + Fp(w64(0));
    return acc;
}

__device__ __forceinline__ Fp dev_derive_fp_blinder(const KeyedBlake3Init& ks,
                                                    uint32_t tree_id,
                                                    uint64_t row_idx,
                                                    uint64_t blinder_idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3250465FU,  // "_FP2"
        tree_id,
        static_cast<uint32_t>(row_idx),
        static_cast<uint32_t>(row_idx >> 32),
        static_cast<uint32_t>(blinder_idx),
        static_cast<uint32_t>(blinder_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 32U, kB3FlagKeyedRoot, out);
    return dev_reduce_512_u32_mod_p(out);
}

__device__ __forceinline__ ExtField dev_derive_ext_row_blinder(const KeyedBlake3Init& ks,
                                                               uint32_t tree_id,
                                                               uint64_t row_idx,
                                                               uint64_t blinder_idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3252455FU,  // "_ER2"
        tree_id,
        static_cast<uint32_t>(row_idx),
        static_cast<uint32_t>(row_idx >> 32),
        static_cast<uint32_t>(blinder_idx),
        static_cast<uint32_t>(blinder_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c0 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 1ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c1 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 2ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c2 = dev_reduce_512_u32_mod_p(out);
    return ExtField(c0, c1, c2);
}

__device__ __forceinline__ ExtField dev_derive_ext_stream_blinder(const KeyedBlake3Init& ks,
                                                                  uint32_t stream_id,
                                                                  uint64_t idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3258455FU,  // "_EX2"
        stream_id,
        static_cast<uint32_t>(idx),
        static_cast<uint32_t>(idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c0 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 1ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c1 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 2ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c2 = dev_reduce_512_u32_mod_p(out);
    return ExtField(c0, c1, c2);
}

__global__ void fill_column_salts_kernel(KeyedBlake3Init ks,
                                         uint32_t tree_id,
                                         uint64_t col_start,
                                         uint64_t count,
                                         uint8_t* __restrict__ salts_out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        const uint64_t col_idx = col_start + i;
        uint32_t cv[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) cv[w] = ks.k[w];
        const uint32_t m[16] = {
            0x504B5A41U,  // "AZKP"
            0x4652505FU,  // "_PRF"
            0x324C535FU,  // "_SL2"
            tree_id,
            static_cast<uint32_t>(col_idx),
            static_cast<uint32_t>(col_idx >> 32),
            0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
        };
        dev_blake3_compress_in_place(cv, m, 0ULL, 24U, kB3FlagKeyedRoot);
        uint4* dst = reinterpret_cast<uint4*>(salts_out + i * 16ULL);
        *dst = make_uint4(cv[0], cv[1], cv[2], cv[3]);
    }
}

__global__ void fill_fp_blinders_kernel(KeyedBlake3Init ks,
                                        uint32_t tree_id,
                                        uint64_t row_start,
                                        uint64_t num_rows,
                                        uint64_t b_tail,
                                        Fp* __restrict__ out_dense) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        out_dense[idx] = dev_derive_fp_blinder(ks, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_blinders_kernel(KeyedBlake3Init ks,
                                         uint32_t tree_id,
                                         uint64_t row_start,
                                         uint64_t num_rows,
                                         uint64_t b_tail,
                                         ExtField* __restrict__ out_dense) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        out_dense[idx] = dev_derive_ext_row_blinder(ks, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_stream_blinders_kernel(KeyedBlake3Init ks,
                                                uint32_t stream_id,
                                                uint64_t idx_start,
                                                uint64_t count,
                                                ExtField* __restrict__ out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = dev_derive_ext_stream_blinder(ks, stream_id, idx_start + i);
    }
}

// ============================================================================
// Fused GPU Blinder Row Combiner Kernels (0 H2D for blinding tail!)
// ============================================================================

__global__ void combine_rows_blinders_fp_kernel(KeyedBlake3Init ks,
                                                uint32_t tree_id,
                                                uint64_t m_rows,
                                                uint64_t b_tail,
                                                const ExtField* __restrict__ w_row,
                                                ExtField* __restrict__ out_tail) {
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= b_tail) return;
    ExtField acc = ExtField::zero();
    for (uint64_t r = 0; r < m_rows; ++r) {
        const ExtField wr = w_row[r];
        if (!wr.is_zero()) {
            const Fp b = dev_derive_fp_blinder(ks, tree_id, r, j);
            acc += wr * b;
        }
    }
    out_tail[j] = acc;
}

__global__ void combine_rows_blinders_ext_kernel(KeyedBlake3Init ks,
                                                 uint32_t tree_id,
                                                 uint64_t m_rows,
                                                 uint64_t b_tail,
                                                 const ExtField* __restrict__ w_row,
                                                 ExtField* __restrict__ out_tail) {
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= b_tail) return;
    ExtField acc = ExtField::zero();
    for (uint64_t r = 0; r < m_rows; ++r) {
        const ExtField wr = w_row[r];
        if (!wr.is_zero()) {
            const ExtField b = dev_derive_ext_row_blinder(ks, tree_id, r, j);
            acc += wr * b;
        }
    }
    out_tail[j] = acc;
}

// ============================================================================
// GPU Tiled Shared-Memory 4-Way-ILP Horner Column Opening Kernels
// ============================================================================

constexpr uint32_t kHornerTileElemsFp = 4096U;
constexpr uint32_t kHornerSubChunkFp = 256U;
constexpr uint32_t kHornerTileElemsExt = 2048U;
constexpr uint32_t kHornerSubChunkExt = 128U;

__global__ void horner_tiles_fp_kernel(const Fp* __restrict__ coeffs,
                                       uint64_t len,
                                       uint64_t base_exp,
                                       const Fp* __restrict__ xs,
                                       uint32_t q,
                                       uint32_t num_tiles,
                                       Fp* __restrict__ partials_out) {
    __shared__ Fp s_c[kHornerSubChunkFp];

    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t k = blockIdx.z * blockDim.x + threadIdx.x;
    const uint64_t tile_start = static_cast<uint64_t>(tile) * kHornerTileElemsFp;
    const uint64_t tile_end = (tile_start + kHornerTileElemsFp < len) ? (tile_start + kHornerTileElemsFp) : len;
    const uint64_t tile_len = tile_end - tile_start;
    const uint32_t num_sub = static_cast<uint32_t>((tile_len + kHornerSubChunkFp - 1ULL) / kHornerSubChunkFp);

    const Fp x = (k < q) ? xs[k] : Fp::one();
    const Fp x2 = x * x;
    const Fp x4 = x2 * x2;
    Fp a0 = Fp::zero(), a1 = Fp::zero(), a2 = Fp::zero(), a3 = Fp::zero();

    const Fp* row_ptr = coeffs + static_cast<uint64_t>(r) * len;
    for (int sc = static_cast<int>(num_sub) - 1; sc >= 0; --sc) {
        const uint64_t sc_global = tile_start + static_cast<uint64_t>(sc) * kHornerSubChunkFp;
        for (uint32_t j = threadIdx.x; j < kHornerSubChunkFp; j += blockDim.x) {
            const uint64_t idx = sc_global + j;
            s_c[j] = (idx < tile_end) ? row_ptr[idx] : Fp::zero();
        }
        __syncthreads();
        if (k < q) {
            #pragma unroll 4
            for (int j = static_cast<int>(kHornerSubChunkFp) - 4; j >= 0; j -= 4) {
                a0 = a0 * x4 + s_c[j + 0];
                a1 = a1 * x4 + s_c[j + 1];
                a2 = a2 * x4 + s_c[j + 2];
                a3 = a3 * x4 + s_c[j + 3];
            }
        }
        __syncthreads();
    }

    if (k < q) {
        Fp val = ((a3 * x + a2) * x + a1) * x + a0;
        const uint64_t exp_pow = base_exp + tile_start;
        if (exp_pow > 0ULL) {
            val *= x.pow(exp_pow);
        }
        partials_out[(static_cast<uint64_t>(r) * num_tiles + tile) * q + k] = val;
    }
}

__global__ void sum_horner_partials_fp_kernel(const Fp* __restrict__ partials,
                                              uint32_t num_tiles,
                                              uint32_t q,
                                              uint32_t chunk_rows,
                                              bool accumulate,
                                              Fp* __restrict__ out_chunk) {
    // 1 block per (k, r) pair? Better: 1 warp per (k, r) or 1 thread per (k, r) when num_tiles <= 2048!
    // Wait: chunk_rows * q <= 16 * 214 = 3424 pairs; with 64 threads per block reducing num_tiles, 3424 blocks saturate 132 SMs!
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t r = pair_idx / q;
    const uint32_t k = pair_idx - r * q;
    if (r >= chunk_rows) return;

    Fp acc = Fp::zero();
    for (uint32_t t = threadIdx.x; t < num_tiles; t += blockDim.x) {
        acc += partials[(static_cast<uint64_t>(r) * num_tiles + t) * q + k];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, acc.v, off));
    }
    __shared__ uint64_t s_warp[8];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) s_warp[warp] = acc.v;
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        Fp v = (lane < nwarps) ? Fp::from_raw_unchecked(s_warp[lane]) : Fp::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.v, off));
        }
        if (lane == 0U) {
            const uint64_t out_idx = static_cast<uint64_t>(k) * chunk_rows + r;
            out_chunk[out_idx] = accumulate ? (out_chunk[out_idx] + v) : v;
        }
    }
}

__global__ void horner_tiles_ext_kernel(const ExtField* __restrict__ coeffs,
                                        uint64_t len,
                                        uint64_t base_exp,
                                        const Fp* __restrict__ xs,
                                        uint32_t q,
                                        uint32_t num_tiles,
                                        ExtField* __restrict__ partials_out) {
    __shared__ ExtField s_c[kHornerSubChunkExt];

    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t k = blockIdx.z * blockDim.x + threadIdx.x;
    const uint64_t tile_start = static_cast<uint64_t>(tile) * kHornerTileElemsExt;
    const uint64_t tile_end = (tile_start + kHornerTileElemsExt < len) ? (tile_start + kHornerTileElemsExt) : len;
    const uint64_t tile_len = tile_end - tile_start;
    const uint32_t num_sub = static_cast<uint32_t>((tile_len + kHornerSubChunkExt - 1ULL) / kHornerSubChunkExt);

    const Fp x = (k < q) ? xs[k] : Fp::one();
    const Fp x2 = x * x;
    ExtField a0 = ExtField::zero(), a1 = ExtField::zero();

    const ExtField* row_ptr = coeffs + static_cast<uint64_t>(r) * len;
    for (int sc = static_cast<int>(num_sub) - 1; sc >= 0; --sc) {
        const uint64_t sc_global = tile_start + static_cast<uint64_t>(sc) * kHornerSubChunkExt;
        for (uint32_t j = threadIdx.x; j < kHornerSubChunkExt; j += blockDim.x) {
            const uint64_t idx = sc_global + j;
            s_c[j] = (idx < tile_end) ? row_ptr[idx] : ExtField::zero();
        }
        __syncthreads();
        if (k < q) {
            #pragma unroll 2
            for (int j = static_cast<int>(kHornerSubChunkExt) - 2; j >= 0; j -= 2) {
                a0 = a0 * x2 + s_c[j + 0];
                a1 = a1 * x2 + s_c[j + 1];
            }
        }
        __syncthreads();
    }

    if (k < q) {
        ExtField val = a1 * x + a0;
        const uint64_t exp_pow = base_exp + tile_start;
        if (exp_pow > 0ULL) {
            val *= x.pow(exp_pow);
        }
        partials_out[(static_cast<uint64_t>(r) * num_tiles + tile) * q + k] = val;
    }
}

__device__ __forceinline__ ExtField dev_warp_reduce_ext(ExtField v) {
    for (int off = 16; off > 0; off >>= 1) {
        v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
        v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
        v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
    }
    return v;
}

__global__ void sum_horner_partials_ext_kernel(const ExtField* __restrict__ partials,
                                               uint32_t num_tiles,
                                               uint32_t q,
                                               uint32_t chunk_rows,
                                               bool accumulate,
                                               ExtField* __restrict__ out_chunk) {
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t r = pair_idx / q;
    const uint32_t k = pair_idx - r * q;
    if (r >= chunk_rows) return;

    ExtField acc = ExtField::zero();
    for (uint32_t t = threadIdx.x; t < num_tiles; t += blockDim.x) {
        acc += partials[(static_cast<uint64_t>(r) * num_tiles + t) * q + k];
    }
    acc = dev_warp_reduce_ext(acc);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = acc.c0.v;
        s_warp[3U * warp + 1U] = acc.c1.v;
        s_warp[3U * warp + 2U] = acc.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            const uint64_t out_idx = static_cast<uint64_t>(k) * chunk_rows + r;
            out_chunk[out_idx] = accumulate ? (out_chunk[out_idx] + v) : v;
        }
    }
}

// ============================================================================
// Streaming GPU Matrix Row-Dot-Product Kernels (RowMerge & bilinear_terms)
// ============================================================================

__global__ void matrix_row_dots_fp_kernel(const Fp* __restrict__ data,
                                          size_t row_stride,
                                          size_t col_offset,
                                          size_t span_len,
                                          const ExtField* __restrict__ q_col,
                                          uint32_t tiles_per_row,
                                          ExtField* __restrict__ block_partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const Fp* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;
    const size_t stride = static_cast<size_t>(tiles_per_row) * blockDim.x;

    detail::WideAcc a0{}, a1{}, a2{};
    for (size_t c = static_cast<size_t>(tile) * blockDim.x + threadIdx.x; c < span_len; c += stride) {
        const uint64_t v = row_ptr[c].v;
        const ExtField q = q_col[c];
        a0.add_mul(q.c0.v, v);
        a1.add_mul(q.c1.v, v);
        a2.add_mul(q.c2.v, v);
    }

    ExtField local(Fp::from_raw_unchecked(a0.reduce_raw()),
                   Fp::from_raw_unchecked(a1.reduce_raw()),
                   Fp::from_raw_unchecked(a2.reduce_raw()));
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

__global__ void matrix_row_dots_ext_kernel(const ExtField* __restrict__ data,
                                           size_t row_stride,
                                           size_t col_offset,
                                           size_t span_len,
                                           const ExtField* __restrict__ q_col,
                                           uint32_t tiles_per_row,
                                           ExtField* __restrict__ block_partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const ExtField* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;
    const size_t stride = static_cast<size_t>(tiles_per_row) * blockDim.x;

    ExtField local = ExtField::zero();
    for (size_t c = static_cast<size_t>(tile) * blockDim.x + threadIdx.x; c < span_len; c += stride) {
        local += q_col[c] * row_ptr[c];
    }
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

__global__ void sum_row_dot_partials_kernel(const ExtField* __restrict__ block_partials,
                                            uint32_t tiles_per_row,
                                            uint32_t chunk_rows,
                                            ExtField* __restrict__ dots_out) {
    const uint32_t r = blockIdx.x;
    if (r >= chunk_rows) return;

    ExtField acc = ExtField::zero();
    for (uint32_t t = threadIdx.x; t < tiles_per_row; t += blockDim.x) {
        acc += block_partials[static_cast<size_t>(r) * tiles_per_row + t];
    }
    acc = dev_warp_reduce_ext(acc);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = acc.c0.v;
        s_warp[3U * warp + 1U] = acc.c1.v;
        s_warp[3U * warp + 2U] = acc.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            dots_out[r] = v;
        }
    }
}

}  // namespace

size_t cuda_query_free_vram_bytes() noexcept {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return 0;
    }
    return free_bytes;
}

CudaMasterLeafHasher::CudaMasterLeafHasher(uint64_t max_col_stripe)
    : max_col_stripe_(max_col_stripe > 0ULL ? max_col_stripe : kMaxColStripe) {}

CudaMasterLeafHasher::~CudaMasterLeafHasher() {
    if (d_state_cv_ != nullptr) {
        (void)cudaFree(d_state_cv_);
        d_state_cv_ = nullptr;
    }
}

void CudaMasterLeafHasher::hash_chunk_fp(const JointMatrixLayout& layout,
                                         uint64_t chunk_rows,
                                         bool is_first,
                                         bool is_last,
                                         std::span<const Fp> chunk_cw_row_major,
                                         std::span<const ExtField> periodic_mask_cw,
                                         std::span<const Salt128> salts,
                                         std::span<Digest256> leaves_out) {
    const uint64_t n_code = layout.n_code;
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(chunk_rows > 0ULL && chunk_rows <= layout.m_rows);
    ARCHZKP_CHECK(chunk_cw_row_major.size() == static_cast<size_t>(chunk_rows) * static_cast<size_t>(n_code));

    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 8ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    ARCHZKP_CHECK(req_slots <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (chunk_rows * sizeof(Fp)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        state_slots_ = req_slots;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * static_cast<uint64_t>(state_slots_) * 32ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_cv_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_cv_.resize(static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_cv_,
                                  static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                       "malloc d_state_cv_fp");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code && state_slots_ == req_slots);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_cv_.size() == static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_cv_ != nullptr) {
                    (void)cudaFree(d_state_cv_);
                    d_state_cv_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_cv_,
                                      static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                           "realloc d_state_cv_fp");
            }
        } else {
            ARCHZKP_CHECK(d_state_cv_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 8ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 64ULL) == 0ULL);
    }

    const uint32_t in_block_in_chunk = is_first ? 0U : static_cast<uint32_t>((bytes_hashed_ >> 6U) & 15ULL);
    const uint32_t in_stack_len = is_first ? 0U : host_popcount_u64(bytes_hashed_ >> 10U);
    const uint64_t next_bytes = bytes_hashed_ + chunk_bytes;
    const uint32_t out_block_in_chunk = static_cast<uint32_t>((next_bytes >> 6U) & 15ULL);
    const uint32_t out_stack_len = host_popcount_u64(next_bytes >> 10U);

    const bool pmask_is_striped = is_first && layout.has_periodic_mask && (layout.n_zk_code > max_col_stripe_);
    DeviceBuf<Fp> d_cw(static_cast<size_t>(chunk_rows) * static_cast<size_t>(eff_stripe), "malloc stripe d_cw_fp");
    DeviceBuf<ExtField> d_pm(
        (is_first && layout.has_periodic_mask)
            ? static_cast<size_t>(pmask_is_striped ? eff_stripe : layout.n_zk_code)
            : 0,
        "malloc stripe d_pm_fp");
    if (is_first && layout.has_periodic_mask && !pmask_is_striped) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pm_fp");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(eff_stripe) * 16ULL : 0, "malloc stripe d_salts_fp");
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(eff_stripe) * 32ULL : 0, "malloc stripe d_leaves_fp");

    std::vector<ExtField> h_pm_stripe;
    if (pmask_is_striped) {
        h_pm_stripe.resize(static_cast<size_t>(eff_stripe));
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);

    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                                  static_cast<size_t>(chunk_rows) * static_cast<size_t>(col_cnt) * sizeof(Fp),
                                  cudaMemcpyHostToDevice),
                       "memcpy stripe d_cw_fp");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(Fp),
                                    chunk_cw_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(Fp),
                                    static_cast<size_t>(col_cnt) * sizeof(Fp),
                                    static_cast<size_t>(chunk_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d stripe d_cw_fp");
        }

        if (is_first) {
            check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                                  static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                       "memcpy stripe d_salts_fp");
            if (pmask_is_striped) {
                for (uint64_t c = 0; c < col_cnt; ++c) {
                    h_pm_stripe[static_cast<size_t>(c)] =
                        periodic_mask_cw[static_cast<size_t>((col_off + c) & zk_mask)];
                }
                check_cuda(cudaMemcpy(d_pm.get(), h_pm_stripe.data(),
                                      static_cast<size_t>(col_cnt) * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "memcpy stripe d_pm_fp");
            }
        } else if (use_host_state_) {
            if (in_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(d_state_cv_,
                                      host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv slot0 H2D fp");
            }
            for (uint32_t s = 0U; s < in_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv stack H2D fp");
            }
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_master_leaves_chunk_fp_kernel<true><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        } else {
            hash_master_leaves_chunk_fp_kernel<false><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_fp_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_fp");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out fp");
        } else if (use_host_state_) {
            if (out_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      d_state_cv_,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv slot0 D2H fp");
            }
            for (uint32_t s = 0U; s < out_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv stack D2H fp");
            }
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        state_slots_ = 0U;
        host_state_cv_.clear();
        host_state_cv_.shrink_to_fit();
    }
}

void CudaMasterLeafHasher::hash_chunk_ext(const JointMatrixLayout& layout,
                                          uint64_t chunk_rows,
                                          bool is_first,
                                          bool is_last,
                                          std::span<const ExtField> chunk_cw_row_major,
                                          std::span<const ExtField> periodic_mask_cw,
                                          std::span<const Salt128> salts,
                                          std::span<Digest256> leaves_out) {
    const uint64_t n_code = layout.n_code;
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(chunk_rows > 0ULL && chunk_rows <= layout.m_rows);
    ARCHZKP_CHECK(chunk_cw_row_major.size() == static_cast<size_t>(chunk_rows) * static_cast<size_t>(n_code));

    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 24ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    ARCHZKP_CHECK(req_slots <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (chunk_rows * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        state_slots_ = req_slots;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * static_cast<uint64_t>(state_slots_) * 32ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_cv_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_cv_.resize(static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_cv_,
                                  static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                       "malloc d_state_cv_ext");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code && state_slots_ == req_slots);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_cv_.size() == static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_cv_ != nullptr) {
                    (void)cudaFree(d_state_cv_);
                    d_state_cv_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_cv_,
                                      static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                           "realloc d_state_cv_ext");
            }
        } else {
            ARCHZKP_CHECK(d_state_cv_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 24ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 64ULL) == 0ULL);
    }

    const uint32_t in_block_in_chunk = is_first ? 0U : static_cast<uint32_t>((bytes_hashed_ >> 6U) & 15ULL);
    const uint32_t in_stack_len = is_first ? 0U : host_popcount_u64(bytes_hashed_ >> 10U);
    const uint64_t next_bytes = bytes_hashed_ + chunk_bytes;
    const uint32_t out_block_in_chunk = static_cast<uint32_t>((next_bytes >> 6U) & 15ULL);
    const uint32_t out_stack_len = host_popcount_u64(next_bytes >> 10U);

    const bool pmask_is_striped = is_first && layout.has_periodic_mask && (layout.n_zk_code > max_col_stripe_);
    DeviceBuf<ExtField> d_cw(static_cast<size_t>(chunk_rows) * static_cast<size_t>(eff_stripe), "malloc stripe d_cw_ext");
    DeviceBuf<ExtField> d_pm(
        (is_first && layout.has_periodic_mask)
            ? static_cast<size_t>(pmask_is_striped ? eff_stripe : layout.n_zk_code)
            : 0,
        "malloc stripe d_pm_ext");
    if (is_first && layout.has_periodic_mask && !pmask_is_striped) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pm_ext");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(eff_stripe) * 16ULL : 0, "malloc stripe d_salts_ext");
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(eff_stripe) * 32ULL : 0, "malloc stripe d_leaves_ext");

    std::vector<ExtField> h_pm_stripe;
    if (pmask_is_striped) {
        h_pm_stripe.resize(static_cast<size_t>(eff_stripe));
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);

    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                                  static_cast<size_t>(chunk_rows) * static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                  cudaMemcpyHostToDevice),
                       "memcpy stripe d_cw_ext");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    chunk_cw_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(ExtField),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    static_cast<size_t>(chunk_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d stripe d_cw_ext");
        }

        if (is_first) {
            check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                                  static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                       "memcpy stripe d_salts_ext");
            if (pmask_is_striped) {
                for (uint64_t c = 0; c < col_cnt; ++c) {
                    h_pm_stripe[static_cast<size_t>(c)] =
                        periodic_mask_cw[static_cast<size_t>((col_off + c) & zk_mask)];
                }
                check_cuda(cudaMemcpy(d_pm.get(), h_pm_stripe.data(),
                                      static_cast<size_t>(col_cnt) * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "memcpy stripe d_pm_ext");
            }
        } else if (use_host_state_) {
            if (in_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(d_state_cv_,
                                      host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv slot0 H2D ext");
            }
            for (uint32_t s = 0U; s < in_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv stack H2D ext");
            }
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_master_leaves_chunk_ext_kernel<true><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        } else {
            hash_master_leaves_chunk_ext_kernel<false><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_ext_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_ext");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out ext");
        } else if (use_host_state_) {
            if (out_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      d_state_cv_,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv slot0 D2H ext");
            }
            for (uint32_t s = 0U; s < out_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv stack D2H ext");
            }
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        state_slots_ = 0U;
        host_state_cv_.clear();
        host_state_cv_.shrink_to_fit();
    }
}

CudaRowCombiner::CudaRowCombiner(size_t k_msg) : k_msg_(k_msg) {
    if (k_msg_ > 0) {
        check_cuda(cudaMalloc(&d_accum_, k_msg_ * sizeof(ExtField)), "malloc CudaRowCombiner d_accum");
        check_cuda(cudaMemset(d_accum_, 0, k_msg_ * sizeof(ExtField)), "memset CudaRowCombiner d_accum");
    }
}

CudaRowCombiner::~CudaRowCombiner() {
    if (d_accum_ != nullptr) {
        (void)cudaFree(d_accum_);
        d_accum_ = nullptr;
    }
}

void CudaRowCombiner::add_chunk_fp(std::span<const Fp> chunk_coeffs_row_major,
                                   size_t chunk_rows,
                                   std::span<const ExtField> w_chunk) {
    if (k_msg_ == 0 || chunk_rows == 0) return;
    ARCHZKP_CHECK(chunk_coeffs_row_major.size() == chunk_rows * k_msg_ && w_chunk.size() == chunk_rows);
    DeviceBuf<Fp> d_coeffs(chunk_coeffs_row_major.size(), "malloc combiner d_coeffs_fp");
    DeviceBuf<ExtField> d_w(chunk_rows, "malloc combiner d_w");
    check_cuda(cudaMemcpy(d_coeffs.get(), chunk_coeffs_row_major.data(),
                          chunk_coeffs_row_major.size() * sizeof(Fp), cudaMemcpyHostToDevice),
               "memcpy combiner d_coeffs_fp");
    check_cuda(cudaMemcpy(d_w.get(), w_chunk.data(), chunk_rows * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_w");

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((k_msg_ + 255ULL) / 256ULL));
    combine_rows_accum_fp_kernel<<<grid, block>>>(d_coeffs.get(), chunk_rows, k_msg_, d_w.get(), d_accum_);
    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_accum_fp");
}

void CudaRowCombiner::add_chunk_ext(std::span<const ExtField> chunk_coeffs_row_major,
                                    size_t chunk_rows,
                                    std::span<const ExtField> w_chunk) {
    if (k_msg_ == 0 || chunk_rows == 0) return;
    ARCHZKP_CHECK(chunk_coeffs_row_major.size() == chunk_rows * k_msg_ && w_chunk.size() == chunk_rows);
    DeviceBuf<ExtField> d_coeffs(chunk_coeffs_row_major.size(), "malloc combiner d_coeffs_ext");
    DeviceBuf<ExtField> d_w(chunk_rows, "malloc combiner d_w");
    check_cuda(cudaMemcpy(d_coeffs.get(), chunk_coeffs_row_major.data(),
                          chunk_coeffs_row_major.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_coeffs_ext");
    check_cuda(cudaMemcpy(d_w.get(), w_chunk.data(), chunk_rows * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_w");

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((k_msg_ + 255ULL) / 256ULL));
    combine_rows_accum_ext_kernel<<<grid, block>>>(d_coeffs.get(), chunk_rows, k_msg_, d_w.get(), d_accum_);
    check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_accum_ext");
}

void CudaRowCombiner::finalize(std::span<ExtField> out_row) {
    ARCHZKP_CHECK(out_row.size() == k_msg_);
    if (k_msg_ == 0) return;
    check_cuda(cudaMemcpy(out_row.data(), d_accum_, k_msg_ * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy CudaRowCombiner out_row");
}

void cuda_hash_master_leaves_fp(const JointMatrixLayout& layout,
                                std::span<const Fp> codeword_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<const Salt128> salts,
                                std::span<Digest256> leaves_out) {
    const size_t n_code = static_cast<size_t>(layout.n_code);
    if (n_code == 0) return;
    ARCHZKP_CHECK(layout.m_rows > 0ULL);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(layout.m_rows) * n_code);
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    CudaMasterLeafHasher hasher;
    hasher.hash_chunk_fp(layout, layout.m_rows, true, true, codeword_row_major, periodic_mask_cw, salts, leaves_out);
}

void cuda_hash_master_leaves_ext(const JointMatrixLayout& layout,
                                 std::span<const ExtField> codeword_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<const Salt128> salts,
                                 std::span<Digest256> leaves_out) {
    const size_t n_code = static_cast<size_t>(layout.n_code);
    if (n_code == 0) return;
    ARCHZKP_CHECK(layout.m_rows > 0ULL);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(layout.m_rows) * n_code);
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    CudaMasterLeafHasher hasher;
    hasher.hash_chunk_ext(layout, layout.m_rows, true, true, codeword_row_major, periodic_mask_cw, salts, leaves_out);
}

void cuda_hash_aux_tree_leaves_ext(uint32_t tree_tag,
                                   uint32_t num_rows,
                                   uint64_t n_code,
                                   std::span<const ExtField> codeword_row_major,
                                   std::span<const Salt128> salts,
                                   std::span<Digest256> leaves_out) {
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(num_rows > 0U);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(n_code));
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);

    const uint64_t total_leaf_bytes = 48ULL + static_cast<uint64_t>(num_rows) * 24ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    ARCHZKP_CHECK(compute_blake3_state_slots(total_leaf_bytes) <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols =
        std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (static_cast<uint64_t>(num_rows) * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, CudaMasterLeafHasher::kMaxColStripe, max_cw_cols});

    DeviceBuf<ExtField> d_cw(static_cast<size_t>(num_rows) * static_cast<size_t>(eff_stripe), "malloc aux d_cw");
    DeviceBuf<uint8_t> d_salts(static_cast<size_t>(eff_stripe) * 16ULL, "malloc aux d_salts");
    DeviceBuf<uint8_t> d_leaves(static_cast<size_t>(eff_stripe) * 32ULL, "malloc aux d_leaves");

    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);
    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), codeword_row_major.data(),
                                  static_cast<size_t>(num_rows) * static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                  cudaMemcpyHostToDevice),
                       "memcpy aux stripe d_cw");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    codeword_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(ExtField),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    static_cast<size_t>(num_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d aux stripe d_cw");
        }
        check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                              static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                   "memcpy aux stripe d_salts");

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_aux_tree_leaves_ext_kernel<true><<<grid, block>>>(
                tree_tag, num_rows, n_code, col_off, col_cnt, col_cnt, d_cw.get(), d_salts.get(), d_leaves.get());
        } else {
            hash_aux_tree_leaves_ext_kernel<false><<<grid, block>>>(
                tree_tag, num_rows, n_code, col_off, col_cnt, col_cnt, d_cw.get(), d_salts.get(), d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_aux_tree_leaves_ext_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_aux_tree_leaves_ext");
        check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                              static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                   "memcpy aux stripe leaves_out");
    }
}

void cuda_combine_rows_fp(std::span<const Fp> coeffs_row_major,
                          size_t m_rows,
                          size_t k_msg,
                          std::span<const ExtField> w_row,
                          std::span<ExtField> out_row) {
    if (k_msg == 0) return;
    ARCHZKP_CHECK(coeffs_row_major.size() == m_rows * k_msg && w_row.size() == m_rows && out_row.size() == k_msg);
    if (m_rows == 0) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }
    const size_t max_chunk_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(512ULL << 20, 1ULL << 30, 8ULL << 30));
    const size_t row_bytes = k_msg * sizeof(Fp);
    const size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(row_bytes, 1));
    CudaRowCombiner comb(k_msg);
    for (size_t r = 0; r < m_rows; r += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r);
        comb.add_chunk_fp(coeffs_row_major.subspan(r * k_msg, cnt * k_msg), cnt, w_row.subspan(r, cnt));
    }
    comb.finalize(out_row);
}

void cuda_combine_rows_ext(std::span<const ExtField> coeffs_row_major,
                           size_t m_rows,
                           size_t k_msg,
                           std::span<const ExtField> w_row,
                           std::span<ExtField> out_row) {
    if (k_msg == 0) return;
    ARCHZKP_CHECK(coeffs_row_major.size() == m_rows * k_msg && w_row.size() == m_rows && out_row.size() == k_msg);
    if (m_rows == 0) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }
    const size_t max_chunk_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(512ULL << 20, 1ULL << 30, 8ULL << 30));
    const size_t row_bytes = k_msg * sizeof(ExtField);
    const size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(row_bytes, 1));
    CudaRowCombiner comb(k_msg);
    for (size_t r = 0; r < m_rows; r += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r);
        comb.add_chunk_ext(coeffs_row_major.subspan(r * k_msg, cnt * k_msg), cnt, w_row.subspan(r, cnt));
    }
    comb.finalize(out_row);
}

void cuda_fill_column_salts(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t col_start,
                            std::span<Salt128> salts_out) {
    const uint64_t n = static_cast<uint64_t>(salts_out.size());
    if (n == 0ULL) return;
    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunk = 1ULL << 24;  // 16M salts = 256 MiB VRAM
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<uint8_t> d_out(static_cast<size_t>(cap) * 16ULL, "malloc d_salts_prf");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_column_salts_kernel<<<blocks, 256>>>(ks, tree_id, col_start + off, cnt, d_out.get());
        check_cuda(cudaGetLastError(), "fill_column_salts_kernel");
        check_cuda(cudaMemcpy(salts_out.data() + static_cast<size_t>(off), d_out.get(),
                              static_cast<size_t>(cnt) * 16ULL, cudaMemcpyDeviceToHost),
                   "D2H fill_column_salts");
    }
}

void cuda_fill_fp_blinders(const Seed256& prf_seed,
                           uint32_t tree_id,
                           uint64_t row_start,
                           uint64_t num_rows,
                           uint64_t b_tail,
                           uint64_t dst_row_stride,
                           std::span<Fp> out_blinders_strided) {
    if (num_rows == 0ULL || b_tail == 0ULL) return;
    ARCHZKP_CHECK(dst_row_stride >= b_tail);
    ARCHZKP_CHECK(out_blinders_strided.size() >= (num_rows - 1ULL) * dst_row_stride + b_tail);

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunkElems = 32ULL * 1024ULL * 1024ULL;  // 256 MiB Fp
    const uint64_t rows_per_chunk = std::max<uint64_t>(1ULL, kMaxChunkElems / b_tail);
    const uint64_t cap_rows = std::min<uint64_t>(num_rows, rows_per_chunk);
    const bool dense_dst = (dst_row_stride == b_tail);

    DeviceBuf<Fp> d_out(static_cast<size_t>(cap_rows * b_tail), "malloc d_fp_blinders");
    std::vector<Fp> h_tmp;
    if (!dense_dst) {
        h_tmp.resize(static_cast<size_t>(cap_rows * b_tail));
    }

    for (uint64_t r0 = 0ULL; r0 < num_rows; r0 += cap_rows) {
        const uint64_t cnt = std::min<uint64_t>(cap_rows, num_rows - r0);
        const uint64_t total = cnt * b_tail;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
        fill_fp_blinders_kernel<<<blocks, 256>>>(ks, tree_id, row_start + r0, cnt, b_tail, d_out.get());
        check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel");
        if (dense_dst) {
            check_cuda(cudaMemcpy(out_blinders_strided.data() + static_cast<size_t>(r0 * b_tail), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H fp_blinders dense");
        } else {
            check_cuda(cudaMemcpy(h_tmp.data(), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H fp_blinders strided");
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 4 && b_tail >= 4096)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                std::memcpy(out_blinders_strided.data() + static_cast<size_t>((r0 + static_cast<uint64_t>(i)) * dst_row_stride),
                            h_tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(b_tail),
                            static_cast<size_t>(b_tail) * sizeof(Fp));
            }
        }
    }
}

void cuda_fill_ext_blinders(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t row_start,
                            uint64_t num_rows,
                            uint64_t b_tail,
                            uint64_t dst_row_stride,
                            std::span<ExtField> out_blinders_strided) {
    if (num_rows == 0ULL || b_tail == 0ULL) return;
    ARCHZKP_CHECK(dst_row_stride >= b_tail);
    ARCHZKP_CHECK(out_blinders_strided.size() >= (num_rows - 1ULL) * dst_row_stride + b_tail);

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunkElems = 10ULL * 1024ULL * 1024ULL;  // ~240 MiB ExtField
    const uint64_t rows_per_chunk = std::max<uint64_t>(1ULL, kMaxChunkElems / b_tail);
    const uint64_t cap_rows = std::min<uint64_t>(num_rows, rows_per_chunk);
    const bool dense_dst = (dst_row_stride == b_tail);

    DeviceBuf<ExtField> d_out(static_cast<size_t>(cap_rows * b_tail), "malloc d_ext_blinders");
    std::vector<ExtField> h_tmp;
    if (!dense_dst) {
        h_tmp.resize(static_cast<size_t>(cap_rows * b_tail));
    }

    for (uint64_t r0 = 0ULL; r0 < num_rows; r0 += cap_rows) {
        const uint64_t cnt = std::min<uint64_t>(cap_rows, num_rows - r0);
        const uint64_t total = cnt * b_tail;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
        fill_ext_blinders_kernel<<<blocks, 256>>>(ks, tree_id, row_start + r0, cnt, b_tail, d_out.get());
        check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel");
        if (dense_dst) {
            check_cuda(cudaMemcpy(out_blinders_strided.data() + static_cast<size_t>(r0 * b_tail), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H ext_blinders dense");
        } else {
            check_cuda(cudaMemcpy(h_tmp.data(), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H ext_blinders strided");
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 4 && b_tail >= 4096)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                std::memcpy(out_blinders_strided.data() + static_cast<size_t>((r0 + static_cast<uint64_t>(i)) * dst_row_stride),
                            h_tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(b_tail),
                            static_cast<size_t>(b_tail) * sizeof(ExtField));
            }
        }
    }
}

void cuda_fill_ext_stream_blinders(const Seed256& prf_seed,
                                   uint32_t stream_id,
                                   uint64_t idx_start,
                                   std::span<ExtField> out) {
    const uint64_t n = static_cast<uint64_t>(out.size());
    if (n == 0ULL) return;
    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunk = 10ULL * 1024ULL * 1024ULL;
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<ExtField> d_out(static_cast<size_t>(cap), "malloc d_ext_stream_blinders");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_ext_stream_blinders_kernel<<<blocks, 256>>>(ks, stream_id, idx_start + off, cnt, d_out.get());
        check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel");
        check_cuda(cudaMemcpy(out.data() + static_cast<size_t>(off), d_out.get(),
                              static_cast<size_t>(cnt) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "D2H ext_stream_blinders");
    }
}

void cuda_open_columns_fp(const Seed256& prf_seed,
                          uint32_t tree_id,
                          std::span<const Fp> data_fp_row_major,
                          uint64_t m_rows,
                          uint64_t k_data,
                          uint64_t b_tail,
                          std::span<const Fp> eval_xs,
                          std::span<Fp> fp_cols_out) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return;
    ARCHZKP_CHECK(data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(fp_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint64_t max_chunk_bytes =
        dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30);
    const uint64_t row_bytes = std::max<uint64_t>(1ULL, (k_data + b_tail) * sizeof(Fp));
    const uint64_t chunk_cap = std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_chunk_bytes / row_bytes));

    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + kHornerTileElemsFp - 1ULL) / kHornerTileElemsFp) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + kHornerTileElemsFp - 1ULL) / kHornerTileElemsFp) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    DeviceBuf<Fp> d_xs(q, "malloc open_fp d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D open_fp d_xs");
    DeviceBuf<Fp> d_data(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp d_data");
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc open_fp d_tail");
    DeviceBuf<Fp> d_partials(static_cast<size_t>(chunk_cap) * max_tiles * q, "malloc open_fp d_partials");
    DeviceBuf<Fp> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc open_fp d_out");
    std::vector<Fp> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;

    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        bool have_val = false;

        if (k_data > 0ULL) {
            check_cuda(cudaMemcpy(d_data.get(), data_fp_row_major.data() + static_cast<size_t>(r0 * k_data),
                                  static_cast<size_t>(cnt * k_data) * sizeof(Fp), cudaMemcpyHostToDevice),
                       "H2D open_fp data");
            const dim3 grid(num_tiles_data, cnt, grid_z);
            horner_tiles_fp_kernel<<<grid, block_x>>>(
                d_data.get(), k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel data");
            sum_horner_partials_fp_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_fp_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
            check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel open");
            const dim3 grid(num_tiles_tail, cnt, grid_z);
            horner_tiles_fp_kernel<<<grid, block_x>>>(
                d_tail.get(), b_tail, k_data, d_xs.get(), q, num_tiles_tail, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel tail");
            sum_horner_partials_fp_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_tail, q, cnt, have_val, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel tail");
            have_val = true;
        }

        if (have_val) {
            check_cuda(cudaMemcpy(h_out_chunk.data(), d_out_chunk.get(),
                                  static_cast<size_t>(q) * cnt * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H open_fp out");
            for (uint32_t k = 0; k < q; ++k) {
                std::memcpy(fp_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            h_out_chunk.data() + static_cast<size_t>(k) * cnt,
                            cnt * sizeof(Fp));
            }
        } else {
            for (uint32_t k = 0; k < q; ++k) {
                std::fill_n(fp_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            cnt, Fp::zero());
            }
        }
    }
}

void cuda_open_columns_ext(const Seed256& prf_seed,
                           uint32_t tree_id,
                           std::span<const ExtField> data_ext_row_major,
                           uint64_t m_rows,
                           uint64_t k_data,
                           uint64_t b_tail,
                           std::span<const Fp> eval_xs,
                           std::span<ExtField> ext_cols_out) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return;
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(ext_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint64_t max_chunk_bytes =
        dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30);
    const uint64_t row_bytes = std::max<uint64_t>(1ULL, (k_data + b_tail) * sizeof(ExtField));
    const uint64_t chunk_cap = std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_chunk_bytes / row_bytes));

    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    DeviceBuf<Fp> d_xs(q, "malloc open_ext d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D open_ext d_xs");
    DeviceBuf<ExtField> d_data(static_cast<size_t>(chunk_cap * k_data), "malloc open_ext d_data");
    DeviceBuf<ExtField> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc open_ext d_tail");
    DeviceBuf<ExtField> d_partials(static_cast<size_t>(chunk_cap) * max_tiles * q, "malloc open_ext d_partials");
    DeviceBuf<ExtField> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc open_ext d_out");
    std::vector<ExtField> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;

    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        bool have_val = false;

        if (k_data > 0ULL) {
            check_cuda(cudaMemcpy(d_data.get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                                  static_cast<size_t>(cnt * k_data) * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "H2D open_ext data");
            const dim3 grid(num_tiles_data, cnt, grid_z);
            horner_tiles_ext_kernel<<<grid, block_x>>>(
                d_data.get(), k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel data");
            sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_ext_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
            check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel open");
            const dim3 grid(num_tiles_tail, cnt, grid_z);
            horner_tiles_ext_kernel<<<grid, block_x>>>(
                d_tail.get(), b_tail, k_data, d_xs.get(), q, num_tiles_tail, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel tail");
            sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_tail, q, cnt, have_val, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel tail");
            have_val = true;
        }

        if (have_val) {
            check_cuda(cudaMemcpy(h_out_chunk.data(), d_out_chunk.get(),
                                  static_cast<size_t>(q) * cnt * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H open_ext out");
            for (uint32_t k = 0; k < q; ++k) {
                std::memcpy(ext_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            h_out_chunk.data() + static_cast<size_t>(k) * cnt,
                            cnt * sizeof(ExtField));
            }
        } else {
            for (uint32_t k = 0; k < q; ++k) {
                std::fill_n(ext_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            cnt, ExtField::zero());
            }
        }
    }
}

void cuda_combine_rows_with_blinders_fp(const Seed256& prf_seed,
                                        uint32_t tree_id,
                                        std::span<const Fp> data_fp_row_major,
                                        uint64_t m_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail,
                                        uint64_t k_msg,
                                        std::span<const ExtField> w_row,
                                        std::span<ExtField> out_row) {
    ARCHZKP_CHECK(data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == static_cast<size_t>(k_msg));
    ARCHZKP_CHECK(k_data + b_tail <= k_msg);
    if (k_msg == 0ULL) return;
    if (m_rows == 0ULL) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }

    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    DeviceBuf<ExtField> d_accum(active_len, "malloc comb_blinders d_accum");
    check_cuda(cudaMemset(d_accum.get(), 0, active_len * sizeof(ExtField)), "memset comb_blinders d_accum");
    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w");
    check_cuda(cudaMemcpy(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField), cudaMemcpyHostToDevice),
               "H2D comb_blinders d_w");

    if (k_data > 0ULL) {
        const uint64_t max_chunk_bytes =
            dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30);
        const uint64_t chunk_rows =
            std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_chunk_bytes / (k_data * sizeof(Fp))));
        DeviceBuf<Fp> d_data(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_fp");
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
            check_cuda(cudaMemcpy(d_data.get(), data_fp_row_major.data() + static_cast<size_t>(r0 * k_data),
                                  cnt * static_cast<size_t>(k_data) * sizeof(Fp), cudaMemcpyHostToDevice),
                       "H2D comb_blinders data_fp");
            combine_rows_accum_fp_kernel<<<grid, 256>>>(
                d_data.get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_accum.get());
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_accum.get() + k_data);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel");
    }

    check_cuda(cudaMemcpy(out_row.data(), d_accum.get(), active_len * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H comb_blinders fp");
    if (active_len < static_cast<size_t>(k_msg)) {
        std::fill(out_row.begin() + static_cast<ptrdiff_t>(active_len), out_row.end(), ExtField::zero());
    }
}

void cuda_combine_rows_with_blinders_ext(const Seed256& prf_seed,
                                         uint32_t tree_id,
                                         std::span<const ExtField> data_ext_row_major,
                                         uint64_t m_rows,
                                         uint64_t k_data,
                                         uint64_t b_tail,
                                         uint64_t k_msg,
                                         std::span<const ExtField> w_row,
                                         std::span<ExtField> out_row) {
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == static_cast<size_t>(k_msg));
    ARCHZKP_CHECK(k_data + b_tail <= k_msg);
    if (k_msg == 0ULL) return;
    if (m_rows == 0ULL) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }

    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    DeviceBuf<ExtField> d_accum(active_len, "malloc comb_blinders d_accum_ext");
    check_cuda(cudaMemset(d_accum.get(), 0, active_len * sizeof(ExtField)), "memset comb_blinders d_accum_ext");
    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w_ext");
    check_cuda(cudaMemcpy(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField), cudaMemcpyHostToDevice),
               "H2D comb_blinders d_w_ext");

    if (k_data > 0ULL) {
        const uint64_t max_chunk_bytes =
            dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30);
        const uint64_t chunk_rows =
            std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_chunk_bytes / (k_data * sizeof(ExtField))));
        DeviceBuf<ExtField> d_data(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_ext");
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
            check_cuda(cudaMemcpy(d_data.get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                                  cnt * static_cast<size_t>(k_data) * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "H2D comb_blinders data_ext");
            combine_rows_accum_ext_kernel<<<grid, 256>>>(
                d_data.get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_accum.get());
            check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_ext_kernel<<<grid, 256>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_accum.get() + k_data);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_ext_kernel");
    }

    check_cuda(cudaMemcpy(out_row.data(), d_accum.get(), active_len * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H comb_blinders ext");
    if (active_len < static_cast<size_t>(k_msg)) {
        std::fill(out_row.begin() + static_cast<ptrdiff_t>(active_len), out_row.end(), ExtField::zero());
    }
}

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries) {
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);

    const size_t max_data_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30));
    constexpr size_t kMaxQPackBytes = 256ULL * 1024ULL * 1024ULL;
    const size_t chunk_rows =
        std::min<size_t>(m_rows, std::max<size_t>(1, max_data_bytes / std::max<size_t>(row_stride * sizeof(Fp), 1)));
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<Fp> d_data(chunk_rows * row_stride, "malloc row_dots d_data_fp");
    DeviceBuf<ExtField> d_partials(chunk_rows * kMaxTilesPerRow, "malloc row_dots d_partials_fp");
    DeviceBuf<ExtField> d_dots(chunk_rows, "malloc row_dots d_dots_fp");

    // Process queries in batches whose packed q_col vectors fit within 256 MiB VRAM
    size_t q_begin = 0;
    while (q_begin < queries.size()) {
        size_t q_end = q_begin;
        size_t pack_elems = 0;
        std::vector<size_t> q_offs;
        while (q_end < queries.size()) {
            const auto& qr = queries[q_end];
            ARCHZKP_CHECK(qr.col_offset <= row_stride && qr.q_col.size() <= row_stride - qr.col_offset);
            ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
            const size_t add_bytes = qr.q_col.size() * sizeof(ExtField);
            if (q_end > q_begin && (pack_elems * sizeof(ExtField) + add_bytes) > kMaxQPackBytes) {
                break;
            }
            q_offs.push_back(pack_elems);
            pack_elems += qr.q_col.size();
            ++q_end;
        }

        DeviceBuf<ExtField> d_q_pack(pack_elems, "malloc row_dots d_q_pack_fp");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            if (!queries[qi].q_col.empty()) {
                check_cuda(cudaMemcpy(d_q_pack.get() + q_offs[qi - q_begin], queries[qi].q_col.data(),
                                      queries[qi].q_col.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "H2D row_dots q_col fp");
            }
        }

        for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
            check_cuda(cudaMemcpy(d_data.get(), data_row_major.data() + r0 * row_stride,
                                  cnt * row_stride * sizeof(Fp), cudaMemcpyHostToDevice),
                       "H2D row_dots data_fp");
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) {
                    std::fill_n(qr.out_dots.data() + r0, cnt, ExtField::zero());
                    continue;
                }
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_fp_kernel<<<grid, 256>>>(
                    d_data.get(), row_stride, qr.col_offset, span_len,
                    d_q_pack.get() + q_offs[qi - q_begin], tiles, d_partials.get());
                check_cuda(cudaGetLastError(), "matrix_row_dots_fp_kernel");
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt), d_dots.get());
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel fp");
                check_cuda(cudaMemcpy(qr.out_dots.data() + r0, d_dots.get(),
                                      cnt * sizeof(ExtField), cudaMemcpyDeviceToHost),
                           "D2H row_dots fp");
            }
        }
        q_begin = q_end;
    }
}

void cuda_matrix_row_dots_batch_ext(std::span<const ExtField> data_row_major,
                                    size_t m_rows,
                                    size_t row_stride,
                                    std::span<const RowDotQuery> queries) {
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);

    const size_t max_data_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(256ULL << 20, 1ULL << 30, 8ULL << 30));
    constexpr size_t kMaxQPackBytes = 256ULL * 1024ULL * 1024ULL;
    const size_t chunk_rows =
        std::min<size_t>(m_rows, std::max<size_t>(1, max_data_bytes / std::max<size_t>(row_stride * sizeof(ExtField), 1)));
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<ExtField> d_data(chunk_rows * row_stride, "malloc row_dots d_data_ext");
    DeviceBuf<ExtField> d_partials(chunk_rows * kMaxTilesPerRow, "malloc row_dots d_partials_ext");
    DeviceBuf<ExtField> d_dots(chunk_rows, "malloc row_dots d_dots_ext");

    size_t q_begin = 0;
    while (q_begin < queries.size()) {
        size_t q_end = q_begin;
        size_t pack_elems = 0;
        std::vector<size_t> q_offs;
        while (q_end < queries.size()) {
            const auto& qr = queries[q_end];
            ARCHZKP_CHECK(qr.col_offset <= row_stride && qr.q_col.size() <= row_stride - qr.col_offset);
            ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
            const size_t add_bytes = qr.q_col.size() * sizeof(ExtField);
            if (q_end > q_begin && (pack_elems * sizeof(ExtField) + add_bytes) > kMaxQPackBytes) {
                break;
            }
            q_offs.push_back(pack_elems);
            pack_elems += qr.q_col.size();
            ++q_end;
        }

        DeviceBuf<ExtField> d_q_pack(pack_elems, "malloc row_dots d_q_pack_ext");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            if (!queries[qi].q_col.empty()) {
                check_cuda(cudaMemcpy(d_q_pack.get() + q_offs[qi - q_begin], queries[qi].q_col.data(),
                                      queries[qi].q_col.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "H2D row_dots q_col ext");
            }
        }

        for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
            check_cuda(cudaMemcpy(d_data.get(), data_row_major.data() + r0 * row_stride,
                                  cnt * row_stride * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "H2D row_dots data_ext");
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) {
                    std::fill_n(qr.out_dots.data() + r0, cnt, ExtField::zero());
                    continue;
                }
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_ext_kernel<<<grid, 256>>>(
                    d_data.get(), row_stride, qr.col_offset, span_len,
                    d_q_pack.get() + q_offs[qi - q_begin], tiles, d_partials.get());
                check_cuda(cudaGetLastError(), "matrix_row_dots_ext_kernel");
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt), d_dots.get());
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel ext");
                check_cuda(cudaMemcpy(qr.out_dots.data() + r0, d_dots.get(),
                                      cnt * sizeof(ExtField), cudaMemcpyDeviceToHost),
                           "D2H row_dots ext");
            }
        }
        q_begin = q_end;
    }
}

void cuda_matrix_row_dots_fp(std::span<const Fp> data_row_major,
                             size_t m_rows,
                             size_t row_stride,
                             size_t col_offset,
                             std::span<const ExtField> q_col,
                             std::span<ExtField> out_dots) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_fp(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1));
}

void cuda_matrix_row_dots_ext(std::span<const ExtField> data_row_major,
                              size_t m_rows,
                              size_t row_stride,
                              size_t col_offset,
                              std::span<const ExtField> q_col,
                              std::span<ExtField> out_dots) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_ext(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1));
}

}  // namespace archzkp::cuda
