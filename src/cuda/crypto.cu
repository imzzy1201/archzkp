#include "archzkp/crypto/crypto.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>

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

    DeviceBuf() noexcept = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    ~DeviceBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
};

__device__ __constant__ uint64_t d_BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

__device__ __forceinline__ uint64_t dev_rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64U - n));
}

__device__ __forceinline__ void dev_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d,
                                      uint64_t x, uint64_t y) {
    a = a + b + x;
    d = dev_rotr64(d ^ a, 32);
    c = c + d;
    b = dev_rotr64(b ^ c, 24);
    a = a + b + y;
    d = dev_rotr64(d ^ a, 16);
    c = c + d;
    b = dev_rotr64(b ^ c, 63);
}

#define DEV_ROUND(v, m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15) \
    do {                                                                                        \
        dev_g(v[0], v[4], v[8], v[12], m[s0], m[s1]);                                           \
        dev_g(v[1], v[5], v[9], v[13], m[s2], m[s3]);                                           \
        dev_g(v[2], v[6], v[10], v[14], m[s4], m[s5]);                                          \
        dev_g(v[3], v[7], v[11], v[15], m[s6], m[s7]);                                          \
        dev_g(v[0], v[5], v[10], v[15], m[s8], m[s9]);                                          \
        dev_g(v[1], v[6], v[11], v[12], m[s10], m[s11]);                                        \
        dev_g(v[2], v[7], v[8], v[13], m[s12], m[s13]);                                         \
        dev_g(v[3], v[4], v[9], v[14], m[s14], m[s15]);                                         \
    } while (0)

__device__ __forceinline__ uint64_t dev_load_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

__device__ __forceinline__ uint64_t dev_bswap64(uint64_t x) {
    const uint32_t lo = static_cast<uint32_t>(x & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(x >> 32);
    const uint32_t slo = __byte_perm(lo, 0, 0x0123);
    const uint32_t shi = __byte_perm(hi, 0, 0x0123);
    return (static_cast<uint64_t>(slo) << 32) | static_cast<uint64_t>(shi);
}

// ============================================================================
// Hopper (sm_90a) 7-Round 32-bit BLAKE3-256 Device Primitives
// ============================================================================

__device__ __constant__ uint32_t kBlake3IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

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

#define DEV_B3_ROUND(s, m, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15) \
    do {                                                                                           \
        dev_b3_g(s[0], s[4], s[8], s[12], m[i0], m[i1]);                                           \
        dev_b3_g(s[1], s[5], s[9], s[13], m[i2], m[i3]);                                           \
        dev_b3_g(s[2], s[6], s[10], s[14], m[i4], m[i5]);                                          \
        dev_b3_g(s[3], s[7], s[11], s[15], m[i6], m[i7]);                                          \
        dev_b3_g(s[0], s[5], s[10], s[15], m[i8], m[i9]);                                          \
        dev_b3_g(s[1], s[6], s[11], s[12], m[i10], m[i11]);                                        \
        dev_b3_g(s[2], s[7], s[8], s[13], m[i12], m[i13]);                                         \
        dev_b3_g(s[3], s[4], s[9], s[14], m[i14], m[i15]);                                         \
    } while (0)

__device__ __forceinline__ void dev_blake3_compress(uint32_t cv[8],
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
    s[8] = kBlake3IV[0];
    s[9] = kBlake3IV[1];
    s[10] = kBlake3IV[2];
    s[11] = kBlake3IV[3];
    s[12] = static_cast<uint32_t>(counter);
    s[13] = static_cast<uint32_t>(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    DEV_B3_ROUND(s, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    DEV_B3_ROUND(s, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    DEV_B3_ROUND(s, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    DEV_B3_ROUND(s, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    DEV_B3_ROUND(s, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    DEV_B3_ROUND(s, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    DEV_B3_ROUND(s, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    cv[0] = s[0] ^ s[8];
    cv[1] = s[1] ^ s[9];
    cv[2] = s[2] ^ s[10];
    cv[3] = s[3] ^ s[11];
    cv[4] = s[4] ^ s[12];
    cv[5] = s[5] ^ s[13];
    cv[6] = s[6] ^ s[14];
    cv[7] = s[7] ^ s[15];
}

#undef DEV_B3_ROUND

__device__ __forceinline__ void dev_blake3_merkle_node(const uint32_t L[8],
                                                       const uint32_t R[8],
                                                       uint32_t out[8]) {
    uint32_t m0[16];
    m0[0] = 0x01U | (L[0] << 8);
    m0[1] = (L[0] >> 24) | (L[1] << 8);
    m0[2] = (L[1] >> 24) | (L[2] << 8);
    m0[3] = (L[2] >> 24) | (L[3] << 8);
    m0[4] = (L[3] >> 24) | (L[4] << 8);
    m0[5] = (L[4] >> 24) | (L[5] << 8);
    m0[6] = (L[5] >> 24) | (L[6] << 8);
    m0[7] = (L[6] >> 24) | (L[7] << 8);
    m0[8] = (L[7] >> 24) | (R[0] << 8);
    m0[9] = (R[0] >> 24) | (R[1] << 8);
    m0[10] = (R[1] >> 24) | (R[2] << 8);
    m0[11] = (R[2] >> 24) | (R[3] << 8);
    m0[12] = (R[3] >> 24) | (R[4] << 8);
    m0[13] = (R[4] >> 24) | (R[5] << 8);
    m0[14] = (R[5] >> 24) | (R[6] << 8);
    m0[15] = (R[6] >> 24) | (R[7] << 8);

    out[0] = kBlake3IV[0];
    out[1] = kBlake3IV[1];
    out[2] = kBlake3IV[2];
    out[3] = kBlake3IV[3];
    out[4] = kBlake3IV[4];
    out[5] = kBlake3IV[5];
    out[6] = kBlake3IV[6];
    out[7] = kBlake3IV[7];
    dev_blake3_compress(out, m0, 0ULL, 64U, 1U);  // CHUNK_START

    uint32_t m1[16];
    m1[0] = R[7] >> 24;
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        m1[i] = 0U;
    }
    dev_blake3_compress(out, m1, 0ULL, 1U, 10U);  // CHUNK_END | ROOT
}

__device__ __forceinline__ void dev_load_digest_u32(const uint32_t* base, uint32_t dst[8]) {
    const uint4* vptr = reinterpret_cast<const uint4*>(base);
    const uint4 v0 = vptr[0];
    const uint4 v1 = vptr[1];
    dst[0] = v0.x;
    dst[1] = v0.y;
    dst[2] = v0.z;
    dst[3] = v0.w;
    dst[4] = v1.x;
    dst[5] = v1.y;
    dst[6] = v1.z;
    dst[7] = v1.w;
}

__device__ __forceinline__ void dev_store_digest_u32(uint32_t* base, const uint32_t src[8]) {
    uint4* vptr = reinterpret_cast<uint4*>(base);
    vptr[0] = make_uint4(src[0], src[1], src[2], src[3]);
    vptr[1] = make_uint4(src[4], src[5], src[6], src[7]);
}

// Fused 5-level BLAKE3-256 Merkle kernel: 256 threads/block read 512 leaves once from HBM3
// and compute 5 levels (256 -> 128 -> 64 -> 32 -> 16 nodes) in shared memory.
__global__ void merkle_fused5_kernel(uint32_t* tree_words, size_t start_level) {
    __shared__ uint32_t smem_a[256][8];
    __shared__ uint32_t smem_b[128][8];

    const uint32_t t = threadIdx.x;
    const size_t base = static_cast<size_t>(blockIdx.x) * 256ULL;

    // Level 0: read 512 children from HBM3, write 256 parents to HBM3 + smem_a
    {
        const size_t idx = start_level + base + t;
        uint32_t L[8], R[8], out[8];
        dev_load_digest_u32(tree_words + (2 * idx) * 8ULL, L);
        dev_load_digest_u32(tree_words + (2 * idx + 1) * 8ULL, R);
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    // Level 1: 128 parents from smem_a -> HBM3 + smem_b
    if (t < 128U) {
        const size_t idx = (start_level >> 1U) + (base >> 1U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_a[2 * t][w];
            R[w] = smem_a[2 * t + 1][w];
        }
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
    }
    __syncthreads();

    // Level 2: 64 parents from smem_b -> HBM3 + smem_a
    if (t < 64U) {
        const size_t idx = (start_level >> 2U) + (base >> 2U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_b[2 * t][w];
            R[w] = smem_b[2 * t + 1][w];
        }
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    // Level 3: 32 parents from smem_a -> HBM3 + smem_b
    if (t < 32U) {
        const size_t idx = (start_level >> 3U) + (base >> 3U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_a[2 * t][w];
            R[w] = smem_a[2 * t + 1][w];
        }
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
    }
    __syncthreads();

    // Level 4: 16 parents from smem_b -> HBM3
    if (t < 16U) {
        const size_t idx = (start_level >> 4U) + (base >> 4U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_b[2 * t][w];
            R[w] = smem_b[2 * t + 1][w];
        }
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
    }
}

// Single-block top-of-tree fused BLAKE3-256 kernel for start_level <= 256 down to root tree[1].
__global__ void merkle_top_fused_kernel(uint32_t* tree_words, size_t start_level) {
    __shared__ uint32_t smem_a[256][8];
    __shared__ uint32_t smem_b[128][8];

    const uint32_t t = threadIdx.x;
    if (t < start_level) {
        const size_t idx = start_level + t;
        uint32_t L[8], R[8], out[8];
        dev_load_digest_u32(tree_words + (2 * idx) * 8ULL, L);
        dev_load_digest_u32(tree_words + (2 * idx + 1) * 8ULL, R);
        dev_blake3_merkle_node(L, R, out);
        dev_store_digest_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    bool read_a = true;
    for (size_t cur = start_level >> 1U; cur >= 1; cur >>= 1U) {
        if (t < cur) {
            const size_t idx = cur + t;
            uint32_t L[8], R[8], out[8];
            if (read_a) {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    L[w] = smem_a[2 * t][w];
                    R[w] = smem_a[2 * t + 1][w];
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    L[w] = smem_b[2 * t][w];
                    R[w] = smem_b[2 * t + 1][w];
                }
            }
            dev_blake3_merkle_node(L, R, out);
            dev_store_digest_u32(tree_words + idx * 8ULL, out);
            if (cur > 1) {
                if (read_a) {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
                } else {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
                }
            }
        }
        __syncthreads();
        read_a = !read_a;
        if (cur == 1) break;
    }
}

// Coalesced 32x32 shared-memory tile transpose + exact BLAKE3 binary CV-stack column leaf kernel.
// Shared-memory cv_stack[10][8] supports up to 2^10 = 1024 chunks (m_rows <= 131069) with 0 B register spills.
template <bool kHasSalt>
__global__ void blake3_salted_fp_columns_kernel(const uint64_t* __restrict__ d_row_major_codewords,
                                                size_t m_rows,
                                                size_t n_cols,
                                                const Salt128* __restrict__ d_salts_or_null,
                                                uint32_t* __restrict__ d_leaves_words_out) {
    constexpr int kWarpsPerBlock = 2;
    __shared__ uint64_t s_tile[kWarpsPerBlock][32][33];
    __shared__ uint32_t s_cv_stack[kWarpsPerBlock][10][8][32];

    const uint32_t warp_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const size_t col = (static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp_id) * 32ULL + lane;
    const bool active = (col < n_cols);

    const size_t total_u64 = m_rows + (kHasSalt ? 2ULL : 0ULL);
    const size_t num_full_blocks = total_u64 >> 3U;
    const uint32_t rem_u64 = static_cast<uint32_t>(total_u64 & 7ULL);

    uint64_t salt_lo = 0ULL;
    uint64_t salt_hi = 0ULL;
    if constexpr (kHasSalt) {
        if (active) {
            const uint8_t* sp = d_salts_or_null[col].data();
            salt_lo = dev_load_u64_le(sp);
            salt_hi = dev_load_u64_le(sp + 8);
        }
    }

    uint32_t cv[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) cv[w] = kBlake3IV[w];

    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint32_t carry = 0U;  // Leading 0x00 Merkle leaf domain byte

    for (size_t tile_base = 0; tile_base < total_u64; tile_base += 32ULL) {
        const uint32_t tile_len = static_cast<uint32_t>(
            (total_u64 - tile_base < 32ULL) ? (total_u64 - tile_base) : 32ULL);
        if (active) {
            for (uint32_t r = 0; r < tile_len; ++r) {
                const size_t v_idx = tile_base + r;
                uint64_t val = 0ULL;
                if constexpr (kHasSalt) {
                    if (v_idx == 0ULL) {
                        val = salt_lo;
                    } else if (v_idx == 1ULL) {
                        val = salt_hi;
                    } else {
                        val = d_row_major_codewords[(v_idx - 2ULL) * n_cols + col];
                    }
                } else {
                    val = d_row_major_codewords[v_idx * n_cols + col];
                }
                s_tile[warp_id][r][lane] = val;
            }
        }
        __syncwarp();

        const uint32_t tile_full_blocks = tile_len >> 3U;
        for (uint32_t blk = 0; blk < tile_full_blocks; ++blk) {
            const uint32_t off = blk << 3U;
            uint32_t m[16];
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                const uint64_t x = s_tile[warp_id][off + k][lane];
                const uint32_t lo = static_cast<uint32_t>(x);
                const uint32_t hi = static_cast<uint32_t>(x >> 32);
                m[2 * k] = carry | (lo << 8);
                m[2 * k + 1] = (lo >> 24) | (hi << 8);
                carry = hi >> 24;
            }
            uint32_t flags = (block_in_chunk == 0U) ? 1U : 0U;
            if (block_in_chunk == 15U) flags |= 2U;
            dev_blake3_compress(cv, m, chunk_counter, 64U, flags);

            if (block_in_chunk == 15U) {
                ++chunk_counter;
                uint64_t total_chunks = chunk_counter;
                while ((total_chunks & 1ULL) == 0ULL) {
                    --cv_stack_len;
                    uint32_t pm[16];
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        pm[w] = s_cv_stack[warp_id][cv_stack_len][w][lane];
                        pm[w + 8] = cv[w];
                        cv[w] = kBlake3IV[w];
                    }
                    dev_blake3_compress(cv, pm, 0ULL, 64U, 4U);  // PARENT
                    total_chunks >>= 1ULL;
                }
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[warp_id][cv_stack_len][w][lane] = cv[w];
                    cv[w] = kBlake3IV[w];
                }
                ++cv_stack_len;
                block_in_chunk = 0U;
            } else {
                ++block_in_chunk;
            }
        }
    }

    const uint32_t rem_off = static_cast<uint32_t>((num_full_blocks & 3ULL) << 3U);
    uint32_t m[16];
    #pragma unroll
    for (uint32_t k = 0; k < 8U; ++k) {
        if (k < rem_u64) {
            const uint64_t x = s_tile[warp_id][rem_off + k][lane];
            const uint32_t lo = static_cast<uint32_t>(x);
            const uint32_t hi = static_cast<uint32_t>(x >> 32);
            m[2 * k] = carry | (lo << 8);
            m[2 * k + 1] = (lo >> 24) | (hi << 8);
            carry = hi >> 24;
        } else if (k == rem_u64) {
            m[2 * k] = carry;
            m[2 * k + 1] = 0U;
        } else {
            m[2 * k] = 0U;
            m[2 * k + 1] = 0U;
        }
    }

    const uint32_t last_flags =
        ((block_in_chunk == 0U) ? 1U : 0U) | 2U | ((cv_stack_len == 0U) ? 8U : 0U);
    dev_blake3_compress(cv, m, chunk_counter, 1U + 8U * rem_u64, last_flags);

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        uint32_t pm[16];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            pm[w] = s_cv_stack[warp_id][cv_stack_len][w][lane];
            pm[w + 8] = cv[w];
            cv[w] = kBlake3IV[w];
        }
        const uint32_t pflags = 4U | ((cv_stack_len == 0U) ? 8U : 0U);
        dev_blake3_compress(cv, pm, 0ULL, 64U, pflags);
    }

    if (active) {
        dev_store_digest_u32(d_leaves_words_out + col * 8ULL, cv);
    }
}

void launch_blake3_merkle_tree_levels(uint32_t* d_tree_words, size_t sub_n) {
    size_t level = sub_n >> 1U;
    while (level >= 256ULL) {
        const int grid = static_cast<int>(level / 256ULL);
        merkle_fused5_kernel<<<grid, 256>>>(d_tree_words, level);
        check_cuda(cudaGetLastError(), "merkle_fused5_kernel launch");
        level >>= 5U;
    }
    if (level >= 1ULL) {
        merkle_top_fused_kernel<<<1, static_cast<int>(level)>>>(d_tree_words, level);
        check_cuda(cudaGetLastError(), "merkle_top_fused_kernel launch");
    }
}

struct PowState {
    unsigned long long winner;
    int found;
    int pad;
};

// High-throughput persistent single-wave multi-SM H100 PoW grinder kernel
// (1-block 41-byte 0x03 || seed || LE64(nonce) BLAKE2b-256 purely in registers).
template <bool kHighNonceZero>
__global__ void pow_grind_kernel(uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint64_t s3_hi,
                                 uint32_t pow_bits, uint64_t base_nonce, uint32_t iters_per_thread,
                                 PowState* d_state) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint32_t shift = (pow_bits < 64U) ? (64U - pow_bits) : 0U;
    const uint64_t h0 = d_BLAKE2B_IV[0] ^ 0x01010020ULL;

    uint64_t m[16];
    m[0] = m0;
    m[1] = m1;
    m[2] = m2;
    m[3] = m3;
    if constexpr (kHighNonceZero) {
        m[5] = 0ULL;
    }
    m[6] = 0ULL;
    m[7] = 0ULL;
    m[8] = 0ULL;
    m[9] = 0ULL;
    m[10] = 0ULL;
    m[11] = 0ULL;
    m[12] = 0ULL;
    m[13] = 0ULL;
    m[14] = 0ULL;
    m[15] = 0ULL;

    uint64_t nonce = base_nonce + tid;
    for (uint32_t it = 0; it < iters_per_thread; ++it) {
        if ((it & 0x1FU) == 0U) {
            int found_flag = 0;
            asm volatile("ld.global.relaxed.gpu.s32 %0, [%1];"
                         : "=r"(found_flag)
                         : "l"(&d_state->found));
            if (found_flag != 0) {
                return;
            }
        }
        m[4] = s3_hi | (nonce << 8);
        if constexpr (!kHighNonceZero) {
            m[5] = (nonce >> 56);
        }

        uint64_t v[16];
        v[0] = h0;
        v[1] = d_BLAKE2B_IV[1];
        v[2] = d_BLAKE2B_IV[2];
        v[3] = d_BLAKE2B_IV[3];
        v[4] = d_BLAKE2B_IV[4];
        v[5] = d_BLAKE2B_IV[5];
        v[6] = d_BLAKE2B_IV[6];
        v[7] = d_BLAKE2B_IV[7];
        v[8] = d_BLAKE2B_IV[0];
        v[9] = d_BLAKE2B_IV[1];
        v[10] = d_BLAKE2B_IV[2];
        v[11] = d_BLAKE2B_IV[3];
        v[12] = d_BLAKE2B_IV[4] ^ 41ULL;
        v[13] = d_BLAKE2B_IV[5];
        v[14] = d_BLAKE2B_IV[6] ^ ~0ULL;
        v[15] = d_BLAKE2B_IV[7];

        DEV_ROUND(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        DEV_ROUND(v, m, 14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
        DEV_ROUND(v, m, 11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4);
        DEV_ROUND(v, m, 7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8);
        DEV_ROUND(v, m, 9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13);
        DEV_ROUND(v, m, 2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9);
        DEV_ROUND(v, m, 12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11);
        DEV_ROUND(v, m, 13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10);
        DEV_ROUND(v, m, 6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5);
        DEV_ROUND(v, m, 10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0);
        DEV_ROUND(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        DEV_ROUND(v, m, 14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);

        const uint64_t out0 = h0 ^ v[0] ^ v[8];
        const uint64_t top64 = dev_bswap64(out0);
        const bool ok = (pow_bits < 64U) ? ((top64 >> shift) == 0ULL) : (top64 == 0ULL);
        if (ok) {
            atomicMin(&d_state->winner, static_cast<unsigned long long>(nonce));
            atomicExch(&d_state->found, 1);
            return;
        }
        nonce += stride;
    }
}

#undef DEV_ROUND

inline uint64_t host_load_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

}  // namespace

void cuda_build_merkle_tree_from_leaves_tiled(std::span<const Digest256> leaves,
                                              std::vector<Digest256>& tree_nodes_out,
                                              size_t max_sub_leaves) {
    const size_t n = leaves.size();
    if (n == 0 || !is_pow2_u64(static_cast<uint64_t>(n))) {
        throw std::invalid_argument("cuda_build_merkle_tree_from_leaves: leaves.size() must be a power of 2");
    }
    if (max_sub_leaves < 2 || !is_pow2_u64(static_cast<uint64_t>(max_sub_leaves))) {
        throw std::invalid_argument("cuda_build_merkle_tree_from_leaves_tiled: max_sub_leaves must be a power of 2 >= 2");
    }
    tree_nodes_out.resize(2 * n);
    tree_nodes_out[0] = Digest256{};
    std::memcpy(tree_nodes_out.data() + n, leaves.data(), n * sizeof(Digest256));
    if (n == 1) {
        return;
    }

    size_t eff_max_sub = (n < max_sub_leaves) ? n : max_sub_leaves;
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
        while (eff_max_sub > 2 && (2ULL * eff_max_sub * sizeof(Digest256)) > (free_vram / 2ULL)) {
            eff_max_sub >>= 1U;
        }
    }

    // Reused <= 2 GiB device subtree buffer (at max_sub_leaves = 2^25: 2 * 2^25 * 32B = 2 GiB).
    DeviceBuf<uint8_t> d_sub(2ULL * eff_max_sub * sizeof(Digest256), "cudaMalloc d_sub_merkle");
    std::vector<Digest256> h_sub_internal;
    if (n > eff_max_sub) {
        h_sub_internal.resize(eff_max_sub);
    }

    size_t cur_n = n;
    while (cur_n > 1) {
        if (cur_n <= eff_max_sub) {
            check_cuda(cudaMemcpy(d_sub.ptr + cur_n * 32ULL,
                                  tree_nodes_out.data() + cur_n,
                                  cur_n * 32ULL,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy merkle top leaves H2D");
            launch_blake3_merkle_tree_levels(reinterpret_cast<uint32_t*>(d_sub.ptr), cur_n);
            check_cuda(cudaDeviceSynchronize(), "merkle fused top sync");
            check_cuda(cudaMemcpy(tree_nodes_out.data() + 1,
                                  d_sub.ptr + 32ULL,
                                  (cur_n - 1ULL) * 32ULL,
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy merkle top internal nodes D2H");
            break;
        }

        const size_t sub_n = eff_max_sub;
        const size_t num_subs = cur_n / sub_n;
        for (size_t s = 0; s < num_subs; ++s) {
            check_cuda(cudaMemcpy(d_sub.ptr + sub_n * 32ULL,
                                  tree_nodes_out.data() + cur_n + s * sub_n,
                                  sub_n * 32ULL,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy merkle subtree leaves H2D");
            launch_blake3_merkle_tree_levels(reinterpret_cast<uint32_t*>(d_sub.ptr), sub_n);
            check_cuda(cudaDeviceSynchronize(), "merkle fused subtree sync");
            check_cuda(cudaMemcpy(h_sub_internal.data() + 1,
                                  d_sub.ptr + 32ULL,
                                  (sub_n - 1ULL) * 32ULL,
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy merkle subtree internal D2H");

            for (size_t local_level = sub_n >> 1U; local_level >= 1; local_level >>= 1U) {
                const size_t global_off = num_subs * local_level + s * local_level;
                std::memcpy(tree_nodes_out.data() + global_off,
                            h_sub_internal.data() + local_level,
                            local_level * sizeof(Digest256));
                if (local_level == 1) break;
            }
        }
        cur_n = num_subs;
    }
}

void cuda_build_merkle_tree_from_leaves(std::span<const Digest256> leaves,
                                        std::vector<Digest256>& tree_nodes_out) {
    constexpr size_t kSubLeaves = (1ULL << 25);  // 2 GiB max device tree buffer
    cuda_build_merkle_tree_from_leaves_tiled(leaves, tree_nodes_out, kSubLeaves);
}

void cuda_blake3_hash_salted_fp_columns(const uint64_t* d_row_major_codewords,
                                        size_t m_rows,
                                        size_t n_cols,
                                        const Salt128* d_salts_or_null,
                                        Digest256* d_leaves_out) {
    if (n_cols == 0) {
        return;
    }
    if (m_rows > 0 && d_row_major_codewords == nullptr) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns: null device codewords pointer");
    }
    if (d_leaves_out == nullptr) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns: null device leaves_out pointer");
    }
    if (m_rows > 131069ULL) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns: m_rows exceeds 10-level CV stack limit (131069)");
    }

    constexpr int kBlock = 64;  // 2 warps = 64 columns per block
    const int grid = static_cast<int>((n_cols + static_cast<size_t>(kBlock) - 1ULL) / static_cast<size_t>(kBlock));
    uint32_t* d_out_words = reinterpret_cast<uint32_t*>(d_leaves_out);
    if (d_salts_or_null != nullptr) {
        blake3_salted_fp_columns_kernel<true><<<grid, kBlock>>>(
            d_row_major_codewords, m_rows, n_cols, d_salts_or_null, d_out_words);
    } else {
        blake3_salted_fp_columns_kernel<false><<<grid, kBlock>>>(
            d_row_major_codewords, m_rows, n_cols, nullptr, d_out_words);
    }
    check_cuda(cudaGetLastError(), "blake3_salted_fp_columns_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "blake3_salted_fp_columns_kernel sync");
}

void cuda_blake3_hash_salted_fp_columns_host(std::span<const Fp> row_major_codewords,
                                             size_t m_rows,
                                             size_t n_cols,
                                             std::span<const Salt128> salts_or_empty,
                                             std::vector<Digest256>& leaves_out) {
    if (m_rows > 0 && n_cols > (SIZE_MAX / m_rows)) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns_host: m_rows * n_cols overflow");
    }
    if (row_major_codewords.size() != m_rows * n_cols) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns_host: codewords size mismatch");
    }
    if (!salts_or_empty.empty() && salts_or_empty.size() != n_cols) {
        throw std::invalid_argument("cuda_blake3_hash_salted_fp_columns_host: salts size mismatch");
    }
    if (n_cols == 0) {
        leaves_out.clear();
        return;
    }

    static_assert(sizeof(Fp) == sizeof(uint64_t), "Fp must be 8 bytes");
    DeviceBuf<uint64_t> d_cw(row_major_codewords.size(), "cudaMalloc d_b3_col_codewords");
    if (!row_major_codewords.empty()) {
        check_cuda(cudaMemcpy(d_cw.ptr,
                              row_major_codewords.data(),
                              row_major_codewords.size() * sizeof(uint64_t),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy d_b3_col_codewords H2D");
    }
    DeviceBuf<Salt128> d_salts(salts_or_empty.size(), "cudaMalloc d_b3_col_salts");
    if (!salts_or_empty.empty()) {
        check_cuda(cudaMemcpy(d_salts.ptr,
                              salts_or_empty.data(),
                              salts_or_empty.size() * sizeof(Salt128),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy d_b3_col_salts H2D");
    }
    DeviceBuf<Digest256> d_out(n_cols, "cudaMalloc d_b3_col_leaves");

    cuda_blake3_hash_salted_fp_columns(d_cw.ptr, m_rows, n_cols, d_salts.ptr, d_out.ptr);

    leaves_out.resize(n_cols);
    check_cuda(cudaMemcpy(leaves_out.data(),
                          d_out.ptr,
                          n_cols * sizeof(Digest256),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy d_b3_col_leaves D2H");
}

uint64_t cuda_grind_pow(const Digest256& pow_seed, uint32_t pow_bits) {
    if (pow_bits == 0U) {
        return 0ULL;
    }
    if (pow_bits > 32U) {
        throw std::invalid_argument("cuda_grind_pow: pow_bits must be <= 32");
    }

    const uint64_t s0 = host_load_u64_le(pow_seed.data() + 0);
    const uint64_t s1 = host_load_u64_le(pow_seed.data() + 8);
    const uint64_t s2 = host_load_u64_le(pow_seed.data() + 16);
    const uint64_t s3 = host_load_u64_le(pow_seed.data() + 24);

    // Pre-pack 41-byte message prefix: 0x03 || pow_seed[0..31] || LE64(nonce)
    const uint64_t m0 = 0x03ULL | (s0 << 8);
    const uint64_t m1 = (s0 >> 56) | (s1 << 8);
    const uint64_t m2 = (s1 >> 56) | (s2 << 8);
    const uint64_t m3 = (s2 >> 56) | (s3 << 8);
    const uint64_t s3_hi = (s3 >> 56);

    DeviceBuf<PowState> d_state(1, "cudaMalloc d_pow_state");

    // Launch a persistent single-wave grid matching active resident blocks so every block
    // executes concurrently from t=0 with zero multi-wave tail stalls.
    constexpr int kBlock = 256;
    int dev = 0;
    int num_sms = 132;
    int blocks_per_sm = 4;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void)cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        (void)cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, pow_grind_kernel<true>, kBlock, 0);
    }
    if (num_sms < 1) num_sms = 132;
    if (blocks_per_sm < 1) blocks_per_sm = 1;
    const int kGrid = num_sms * blocks_per_sm;
    constexpr uint32_t kIters = 65536U;
    const uint64_t batch_size = static_cast<uint64_t>(kGrid) * kBlock * kIters;
    constexpr uint64_t kMaxLowNonce = (1ULL << 56) - 1ULL;

    uint64_t base_nonce = 0ULL;
    PowState h_state{~0ULL, 0, 0};

    while (h_state.found == 0) {
        h_state = PowState{~0ULL, 0, 0};
        check_cuda(cudaMemcpy(d_state.ptr, &h_state, sizeof(PowState), cudaMemcpyHostToDevice),
                   "cudaMemcpy d_pow_state init");

        const bool high_nonce_zero = (batch_size <= kMaxLowNonce) && (base_nonce <= kMaxLowNonce - batch_size);
        if (high_nonce_zero) {
            pow_grind_kernel<true><<<kGrid, kBlock>>>(
                m0, m1, m2, m3, s3_hi, pow_bits, base_nonce, kIters, d_state.ptr);
        } else {
            pow_grind_kernel<false><<<kGrid, kBlock>>>(
                m0, m1, m2, m3, s3_hi, pow_bits, base_nonce, kIters, d_state.ptr);
        }
        check_cuda(cudaGetLastError(), "pow_grind_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "pow_grind_kernel sync");

        check_cuda(cudaMemcpy(&h_state, d_state.ptr, sizeof(PowState), cudaMemcpyDeviceToHost),
                   "D2H d_pow_state");
        if (h_state.found != 0) {
            break;
        }
        if (base_nonce > UINT64_MAX - batch_size) {
            throw std::runtime_error("cuda_grind_pow: 64-bit nonce space exhausted without solution");
        }
        base_nonce += batch_size;
    }

    return static_cast<uint64_t>(h_state.winner);
}

}  // namespace archzkp::cuda
