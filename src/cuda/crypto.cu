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

__device__ __forceinline__ void dev_blake2b_256_one_block(const uint64_t m[16], uint64_t msg_len,
                                                          uint64_t out[4]) {
    uint64_t v[16];
    const uint64_t h0 = d_BLAKE2B_IV[0] ^ 0x01010020ULL;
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
    v[12] = d_BLAKE2B_IV[4] ^ msg_len;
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

    out[0] = h0 ^ v[0] ^ v[8];
    out[1] = d_BLAKE2B_IV[1] ^ v[1] ^ v[9];
    out[2] = d_BLAKE2B_IV[2] ^ v[2] ^ v[10];
    out[3] = d_BLAKE2B_IV[3] ^ v[3] ^ v[11];
}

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

__device__ __forceinline__ void dev_store_u64_le(uint8_t* p, uint64_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFULL);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFULL);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFULL);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFULL);
    p[4] = static_cast<uint8_t>((v >> 32) & 0xFFULL);
    p[5] = static_cast<uint8_t>((v >> 40) & 0xFFULL);
    p[6] = static_cast<uint8_t>((v >> 48) & 0xFFULL);
    p[7] = static_cast<uint8_t>((v >> 56) & 0xFFULL);
}

__device__ __forceinline__ uint64_t dev_bswap64(uint64_t x) {
    const uint32_t lo = static_cast<uint32_t>(x & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(x >> 32);
    const uint32_t slo = __byte_perm(lo, 0, 0x0123);
    const uint32_t shi = __byte_perm(hi, 0, 0x0123);
    return (static_cast<uint64_t>(slo) << 32) | static_cast<uint64_t>(shi);
}

// Each thread computes one internal Merkle node: tree[idx] = BLAKE2b-256(0x01 || tree[2*idx] || tree[2*idx+1]).
__global__ void merkle_level_kernel(uint8_t* tree_bytes, size_t level_start) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= level_start) return;

    const size_t idx = level_start + i;
    const uint8_t* L = tree_bytes + (2 * idx) * 32;
    const uint8_t* R = tree_bytes + (2 * idx + 1) * 32;

    // Pack 65-byte block (0x01 || L[0..31] || R[0..31]) into 16 little-endian uint64_t words
    const uint64_t l0 = dev_load_u64_le(L + 0);
    const uint64_t l1 = dev_load_u64_le(L + 8);
    const uint64_t l2 = dev_load_u64_le(L + 16);
    const uint64_t l3 = dev_load_u64_le(L + 24);
    const uint64_t r0 = dev_load_u64_le(R + 0);
    const uint64_t r1 = dev_load_u64_le(R + 8);
    const uint64_t r2 = dev_load_u64_le(R + 16);
    const uint64_t r3 = dev_load_u64_le(R + 24);

    uint64_t m[16];
    m[0] = 0x01ULL | (l0 << 8);
    m[1] = (l0 >> 56) | (l1 << 8);
    m[2] = (l1 >> 56) | (l2 << 8);
    m[3] = (l2 >> 56) | (l3 << 8);
    m[4] = (l3 >> 56) | (r0 << 8);
    m[5] = (r0 >> 56) | (r1 << 8);
    m[6] = (r1 >> 56) | (r2 << 8);
    m[7] = (r2 >> 56) | (r3 << 8);
    m[8] = (r3 >> 56);
    m[9] = 0ULL;
    m[10] = 0ULL;
    m[11] = 0ULL;
    m[12] = 0ULL;
    m[13] = 0ULL;
    m[14] = 0ULL;
    m[15] = 0ULL;

    uint64_t out[4];
    dev_blake2b_256_one_block(m, 65ULL, out);

    uint8_t* dst = tree_bytes + idx * 32;
    dev_store_u64_le(dst + 0, out[0]);
    dev_store_u64_le(dst + 8, out[1]);
    dev_store_u64_le(dst + 16, out[2]);
    dev_store_u64_le(dst + 24, out[3]);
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

    constexpr int kBlock = 256;
    size_t cur_n = n;
    while (cur_n > 1) {
        if (cur_n <= eff_max_sub) {
            check_cuda(cudaMemcpy(d_sub.ptr + cur_n * 32ULL,
                                  tree_nodes_out.data() + cur_n,
                                  cur_n * 32ULL,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy merkle top leaves H2D");
            for (size_t level = cur_n >> 1U; level >= 1; level >>= 1U) {
                const int grid = static_cast<int>((level + kBlock - 1) / kBlock);
                merkle_level_kernel<<<grid, kBlock>>>(d_sub.ptr, level);
                check_cuda(cudaGetLastError(), "merkle_level_kernel top launch");
                if (level == 1) break;
            }
            check_cuda(cudaDeviceSynchronize(), "merkle_level_kernel top sync");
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
            for (size_t level = sub_n >> 1U; level >= 1; level >>= 1U) {
                const int grid = static_cast<int>((level + kBlock - 1) / kBlock);
                merkle_level_kernel<<<grid, kBlock>>>(d_sub.ptr, level);
                check_cuda(cudaGetLastError(), "merkle_level_kernel subtree launch");
                if (level == 1) break;
            }
            check_cuda(cudaDeviceSynchronize(), "merkle_level_kernel subtree sync");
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
