#include "archzkp/crypto/crypto.hpp"

#include "archzkp/common/tier_config.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp {

namespace {

constexpr uint64_t BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

constexpr uint8_t BLAKE2B_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

inline uint64_t rotr64(uint64_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (64U - n));
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFULL);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFULL);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFULL);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFULL);
    p[4] = static_cast<uint8_t>((v >> 32) & 0xFFULL);
    p[5] = static_cast<uint8_t>((v >> 40) & 0xFFULL);
    p[6] = static_cast<uint8_t>((v >> 48) & 0xFFULL);
    p[7] = static_cast<uint8_t>((v >> 56) & 0xFFULL);
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

inline void blake2b_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d,
                      uint64_t x, uint64_t y) noexcept {
    a = a + b + x;
    d = rotr64(d ^ a, 32);
    c = c + d;
    b = rotr64(b ^ c, 24);
    a = a + b + y;
    d = rotr64(d ^ a, 16);
    c = c + d;
    b = rotr64(b ^ c, 63);
}

// Fast 1-block BLAKE2b-256 of (0x03 || pow_seed[32] || u64_le(nonce)) returning big-endian top 64 bits.
inline uint64_t pow_eval_top64(const uint64_t seed_words[4], uint64_t nonce) noexcept {
    uint64_t m[16] = {
        0x03ULL | (seed_words[0] << 8),
        (seed_words[0] >> 56) | (seed_words[1] << 8),
        (seed_words[1] >> 56) | (seed_words[2] << 8),
        (seed_words[2] >> 56) | (seed_words[3] << 8),
        (seed_words[3] >> 56) | (nonce << 8),
        (nonce >> 56),
        0ULL, 0ULL,
        0ULL, 0ULL, 0ULL, 0ULL,
        0ULL, 0ULL, 0ULL, 0ULL,
    };

    uint64_t v[16];
    const uint64_t h0 = BLAKE2B_IV[0] ^ 0x01010020ULL;
    v[0] = h0;
    v[1] = BLAKE2B_IV[1];
    v[2] = BLAKE2B_IV[2];
    v[3] = BLAKE2B_IV[3];
    v[4] = BLAKE2B_IV[4];
    v[5] = BLAKE2B_IV[5];
    v[6] = BLAKE2B_IV[6];
    v[7] = BLAKE2B_IV[7];
    v[8] = BLAKE2B_IV[0];
    v[9] = BLAKE2B_IV[1];
    v[10] = BLAKE2B_IV[2];
    v[11] = BLAKE2B_IV[3];
    v[12] = BLAKE2B_IV[4] ^ 41ULL;  // t0 = 41 bytes (0x03 || 32B seed || 8B nonce)
    v[13] = BLAKE2B_IV[5];          // t1 = 0
    v[14] = BLAKE2B_IV[6] ^ ~0ULL;  // f0 = ~0 (final block)
    v[15] = BLAKE2B_IV[7];

    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = BLAKE2B_SIGMA[r];
        blake2b_g(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        blake2b_g(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        blake2b_g(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        blake2b_g(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        blake2b_g(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        blake2b_g(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        blake2b_g(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        blake2b_g(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }

    const uint64_t out0 = h0 ^ v[0] ^ v[8];
    // Convert LE digest bytes [0..7] into big-endian uint64 for MSB leading-zero check
    return ((out0 & 0x00000000000000FFULL) << 56) |
           ((out0 & 0x000000000000FF00ULL) << 40) |
           ((out0 & 0x0000000000FF0000ULL) << 24) |
           ((out0 & 0x00000000FF000000ULL) << 8) |
           ((out0 & 0x000000FF00000000ULL) >> 8) |
           ((out0 & 0x0000FF0000000000ULL) >> 24) |
           ((out0 & 0x00FF000000000000ULL) >> 40) |
           ((out0 & 0xFF00000000000000ULL) >> 56);
}

inline bool check_top64_pow(uint64_t top64, uint32_t pow_bits) noexcept {
    if (pow_bits == 0U) return true;
    if (pow_bits >= 64U) return top64 == 0ULL;
    return (top64 >> (64U - pow_bits)) == 0ULL;
}

uint64_t cpu_grind_pow(const Digest256& pow_seed, uint32_t pow_bits) {
    if (pow_bits == 0U) {
        return 0ULL;
    }
    if (pow_bits > 32U) {
        throw std::invalid_argument("grind_pow: pow_bits must be <= 32");
    }

    uint64_t seed_words[4];
    for (int i = 0; i < 4; ++i) {
        seed_words[i] = load_u64_le(pow_seed.data() + 8 * i);
    }

    std::atomic<bool> found{false};
    std::atomic<uint64_t> winner{UINT64_MAX};

#if defined(_OPENMP)
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        uint64_t nonce = static_cast<uint64_t>(tid);
        const uint64_t stride = static_cast<uint64_t>(nthreads);
        while (!found.load(std::memory_order_relaxed)) {
            const uint64_t top64 = pow_eval_top64(seed_words, nonce);
            if (check_top64_pow(top64, pow_bits)) {
                uint64_t prev = winner.load(std::memory_order_relaxed);
                while (nonce < prev && !winner.compare_exchange_weak(prev, nonce, std::memory_order_relaxed)) {}
                found.store(true, std::memory_order_relaxed);
                break;
            }
            if (nonce > UINT64_MAX - stride) {
                break;
            }
            nonce += stride;
        }
    }
#else
    for (uint64_t nonce = 0;; ++nonce) {
        if (check_top64_pow(pow_eval_top64(seed_words, nonce), pow_bits)) {
            winner.store(nonce, std::memory_order_relaxed);
            found.store(true, std::memory_order_relaxed);
            break;
        }
        if (nonce == UINT64_MAX) {
            break;
        }
    }
#endif
    if (!found.load(std::memory_order_relaxed)) {
        throw std::runtime_error("cpu_grind_pow: 64-bit nonce space exhausted without solution");
    }
    return winner.load(std::memory_order_relaxed);
}

constexpr uint8_t DOMAIN_TAG_TRANSCRIPT = 0x02;
constexpr uint8_t DOMAIN_TAG_POW_WORK = 0x03;

constexpr uint8_t OP_ABSORB_BYTES = 0x01;
constexpr uint8_t OP_ABSORB_U64 = 0x02;
constexpr uint8_t OP_ABSORB_DIGEST = 0x03;
constexpr uint8_t OP_ABSORB_FP = 0x04;
constexpr uint8_t OP_ABSORB_EXT = 0x05;
constexpr uint8_t OP_ABSORB_FP_VEC = 0x06;
constexpr uint8_t OP_ABSORB_EXT_VEC = 0x07;
constexpr uint8_t OP_SQUEEZE_FP = 0x10;
constexpr uint8_t OP_SQUEEZE_EXT = 0x11;
constexpr uint8_t OP_SQUEEZE_EXT_VEC = 0x12;
constexpr uint8_t OP_SQUEEZE_INDICES = 0x13;
constexpr uint8_t OP_SQUEEZE_U64 = 0x14;
constexpr uint8_t OP_POW_SEED = 0x20;
constexpr uint8_t OP_POW_ABSORB = 0x21;

}  // namespace

void Blake2bState::init(size_t out_len, std::span<const uint8_t> key) {
    if (out_len == 0 || out_len > 64) {
        throw std::invalid_argument("Blake2bState::init: out_len must be in [1, 64]");
    }
    if (key.size() > 64) {
        throw std::invalid_argument("Blake2bState::init: key_len must be <= 64");
    }

    for (int i = 0; i < 8; ++i) {
        h_[i] = BLAKE2B_IV[i];
    }
    // Parameter block word 0: fanout=1, depth=1, key_len, out_len
    h_[0] ^= 0x01010000ULL ^ (static_cast<uint64_t>(key.size()) << 8) ^ static_cast<uint64_t>(out_len);
    t_[0] = 0ULL;
    t_[1] = 0ULL;
    buflen_ = 0;
    out_len_ = out_len;
    initialized_ = true;

    if (!key.empty()) {
        std::memset(buf_, 0, sizeof(buf_));
        std::memcpy(buf_, key.data(), key.size());
        buflen_ = 128;  // RFC 7693: zero-padded 128-byte key block, compressed lazily
    }
}

void Blake2bState::compress(const uint8_t block[128], bool last) noexcept {
    uint64_t m[16];
    for (int i = 0; i < 16; ++i) {
        m[i] = load_u64_le(block + 8 * i);
    }

    uint64_t v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = h_[i];
        v[i + 8] = BLAKE2B_IV[i];
    }
    v[12] ^= t_[0];
    v[13] ^= t_[1];
    if (last) {
        v[14] = ~v[14];
    }

    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = BLAKE2B_SIGMA[r];
        blake2b_g(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        blake2b_g(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        blake2b_g(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        blake2b_g(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        blake2b_g(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        blake2b_g(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        blake2b_g(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        blake2b_g(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        h_[i] ^= v[i] ^ v[i + 8];
    }
}

void Blake2bState::update(std::span<const uint8_t> data) noexcept {
    const uint8_t* in = data.data();
    size_t inlen = data.size();
    while (inlen > 0) {
        if (buflen_ == 128) {
            t_[0] += 128ULL;
            if (t_[0] < 128ULL) {
                ++t_[1];
            }
            compress(buf_, false);
            buflen_ = 0;
        }
        const size_t take = (128 - buflen_ < inlen) ? (128 - buflen_) : inlen;
        std::memcpy(buf_ + buflen_, in, take);
        buflen_ += take;
        in += take;
        inlen -= take;
    }
}

void Blake2bState::update_u8(uint8_t v) noexcept {
    update(std::span<const uint8_t>(&v, 1));
}

void Blake2bState::update_u32_le(uint32_t v) noexcept {
    uint8_t tmp[4];
    store_u32_le(tmp, v);
    update(tmp);
}

void Blake2bState::update_u64_le(uint64_t v) noexcept {
    uint8_t tmp[8];
    store_u64_le(tmp, v);
    update(tmp);
}

void Blake2bState::finalize(std::span<uint8_t> out) {
    if (!initialized_) {
        throw std::logic_error("Blake2bState::finalize called before init()");
    }
    if (out.size() != out_len_) {
        throw std::invalid_argument("Blake2bState::finalize: output span size mismatch");
    }

    t_[0] += static_cast<uint64_t>(buflen_);
    if (t_[0] < static_cast<uint64_t>(buflen_)) {
        ++t_[1];
    }
    if (buflen_ < 128) {
        std::memset(buf_ + buflen_, 0, 128 - buflen_);
    }
    compress(buf_, true);

    uint8_t full[64];
    for (int i = 0; i < 8; ++i) {
        store_u64_le(full + 8 * i, h_[i]);
    }
    std::memcpy(out.data(), full, out_len_);
    initialized_ = false;
}

Digest256 Blake2bState::finalize_256() {
    Digest256 out{};
    finalize(out);
    return out;
}

Digest512 Blake2bState::finalize_512() {
    Digest512 out{};
    finalize(out);
    return out;
}

Digest256 blake2b_256(std::span<const uint8_t> data) {
    Blake2bState st;
    st.init(32);
    st.update(data);
    return st.finalize_256();
}

Digest512 blake2b_512(std::span<const uint8_t> data) {
    Blake2bState st;
    st.init(64);
    st.update(data);
    return st.finalize_512();
}

Digest256 blake2b_256_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data) {
    Blake2bState st;
    st.init(32, key);
    st.update(data);
    return st.finalize_256();
}

Digest512 blake2b_512_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data) {
    Blake2bState st;
    st.init(64, key);
    st.update(data);
    return st.finalize_512();
}

Digest256 blake2b_merkle_leaf(std::span<const uint8_t> payload) {
    Blake2bState st;
    st.init(32);
    st.update_u8(0x00);
    st.update(payload);
    return st.finalize_256();
}

Digest256 blake2b_merkle_node(const Digest256& left, const Digest256& right) {
    uint8_t buf[65];
    buf[0] = 0x01;
    std::memcpy(buf + 1, left.data(), 32);
    std::memcpy(buf + 33, right.data(), 32);
    return blake2b_256(buf);
}

void build_merkle_tree_from_leaves(std::span<const Digest256> leaves,
                                   std::vector<Digest256>& tree_nodes_out,
                                   bool prefer_cuda) {
    const size_t n = leaves.size();
    if (!is_pow2_u64(static_cast<uint64_t>(n))) {
        throw std::invalid_argument("build_merkle_tree_from_leaves: leaves.size() must be a power of 2");
    }

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && n >= 2 && is_cuda_available()) {
        cuda::cuda_build_merkle_tree_from_leaves(leaves, tree_nodes_out);
        return;
    }
#else
    (void)prefer_cuda;
#endif

    tree_nodes_out.resize(2 * n);
    tree_nodes_out[0] = Digest256{};
    std::memcpy(tree_nodes_out.data() + n, leaves.data(), n * sizeof(Digest256));

    for (size_t level = n >> 1; level >= 1; level >>= 1) {
        if (level >= 256) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t i = 0; i < level; ++i) {
                const size_t idx = level + i;
                tree_nodes_out[idx] = blake2b_merkle_node(tree_nodes_out[2 * idx], tree_nodes_out[2 * idx + 1]);
            }
        } else {
            for (size_t i = 0; i < level; ++i) {
                const size_t idx = level + i;
                tree_nodes_out[idx] = blake2b_merkle_node(tree_nodes_out[2 * idx], tree_nodes_out[2 * idx + 1]);
            }
        }
        if (level == 1) {
            break;
        }
    }
}

Fp reduce_512_mod_p(const Digest512& digest) noexcept {
    // Interpret 64 bytes as 512-bit little-endian unsigned integer sum_{k=0}^{7} w_k * 2^(64*k) mod P.
    // Since 2^64 == GOLDILOCKS_EPS (mod P), apply Horner's rule from k=7 down to 0.
    constexpr Fp eps = Fp::from_raw_unchecked(GOLDILOCKS_EPS);
    Fp acc = Fp(load_u64_le(digest.data() + 7 * 8));
    for (int k = 6; k >= 0; --k) {
        acc = acc * eps + Fp(load_u64_le(digest.data() + k * 8));
    }
    return acc;
}

uint32_t count_leading_zero_bits(const Digest256& digest) noexcept {
    uint32_t count = 0;
    for (size_t i = 0; i < 32; ++i) {
        const uint8_t b = digest[i];
        if (b == 0) {
            count += 8;
        } else {
            for (int bit = 7; bit >= 0; --bit) {
                if ((b & (1U << bit)) != 0U) {
                    return count;
                }
                ++count;
            }
        }
    }
    return count;
}

// ============================================================================
// PrfDeriver
// ============================================================================

Salt128 PrfDeriver::derive_column_salt(uint32_t tree_id, uint64_t col_idx) const {
    uint8_t msg[24];
    std::memcpy(msg, "AZKP_PRF_SL1", 12);
    store_u32_le(msg + 12, tree_id);
    store_u64_le(msg + 16, col_idx);
    const Digest256 d = blake2b_256_keyed(seed_, msg);
    Salt128 out{};
    std::memcpy(out.data(), d.data(), 16);
    return out;
}

Fp PrfDeriver::derive_fp_blinder(uint32_t table_id, uint64_t row_idx, uint64_t blinder_idx) const {
    uint8_t msg[32];
    std::memcpy(msg, "AZKP_PRF_FP1", 12);
    store_u32_le(msg + 12, table_id);
    store_u64_le(msg + 16, row_idx);
    store_u64_le(msg + 24, blinder_idx);
    return reduce_512_mod_p(blake2b_512_keyed(seed_, msg));
}

ExtField PrfDeriver::derive_ext_blinder(uint32_t stream_id, uint64_t idx) const {
    uint8_t msg[25];
    std::memcpy(msg, "AZKP_PRF_EX1", 12);
    store_u32_le(msg + 12, stream_id);
    store_u64_le(msg + 16, idx);

    Fp limbs[3];
    for (uint8_t limb = 0; limb < 3; ++limb) {
        msg[24] = limb;
        limbs[limb] = reduce_512_mod_p(blake2b_512_keyed(seed_, msg));
    }
    return ExtField(limbs[0], limbs[1], limbs[2]);
}

void PrfDeriver::fill_fp_blinders(uint32_t table_id, uint64_t row_idx, std::span<Fp> out) const {
    const size_t n = out.size();
    if (n >= 1024) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < n; ++i) {
            out[i] = derive_fp_blinder(table_id, row_idx, static_cast<uint64_t>(i));
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            out[i] = derive_fp_blinder(table_id, row_idx, static_cast<uint64_t>(i));
        }
    }
}

// ============================================================================
// Transcript
// ============================================================================

Transcript::Transcript(std::string_view domain_tag) {
    Blake2bState st;
    st.init(32);
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    static constexpr const char kInitTag[16] = "AZKP_FS_INIT_V1";
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kInitTag), 15));
    st.update_u64_le(static_cast<uint64_t>(domain_tag.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(domain_tag.data()), domain_tag.size()));
    state_ = st.finalize_256();
}

void Transcript::absorb_tagged(uint8_t op_tag, std::string_view label, std::span<const uint8_t> payload) {
    Blake2bState st;
    st.init(32);
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    st.update(state_);
    st.update_u8(op_tag);
    st.update_u64_le(static_cast<uint64_t>(label.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    st.update_u64_le(static_cast<uint64_t>(payload.size()));
    st.update(payload);
    state_ = st.finalize_256();
}

void Transcript::absorb_bytes(std::string_view label, std::span<const uint8_t> data) {
    absorb_tagged(OP_ABSORB_BYTES, label, data);
}

void Transcript::absorb_u64(std::string_view label, uint64_t value) {
    uint8_t buf[8];
    store_u64_le(buf, value);
    absorb_tagged(OP_ABSORB_U64, label, buf);
}

void Transcript::absorb_digest(std::string_view label, const Digest256& digest) {
    absorb_tagged(OP_ABSORB_DIGEST, label, digest);
}

void Transcript::absorb_fp(std::string_view label, Fp value) {
    uint8_t buf[8];
    store_u64_le(buf, value.v);
    absorb_tagged(OP_ABSORB_FP, label, buf);
}

void Transcript::absorb_ext(std::string_view label, ExtField value) {
    uint8_t buf[24];
    store_u64_le(buf, value.c0.v);
    store_u64_le(buf + 8, value.c1.v);
    store_u64_le(buf + 16, value.c2.v);
    absorb_tagged(OP_ABSORB_EXT, label, buf);
}

void Transcript::absorb_fp_vec(std::string_view label, std::span<const Fp> values) {
    Blake2bState st;
    st.init(32);
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    st.update(state_);
    st.update_u8(OP_ABSORB_FP_VEC);
    st.update_u64_le(static_cast<uint64_t>(label.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    st.update_u64_le(static_cast<uint64_t>(values.size()));
    for (const Fp& x : values) {
        st.update_u64_le(x.v);
    }
    state_ = st.finalize_256();
}

void Transcript::absorb_ext_vec(std::string_view label, std::span<const ExtField> values) {
    Blake2bState st;
    st.init(32);
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    st.update(state_);
    st.update_u8(OP_ABSORB_EXT_VEC);
    st.update_u64_le(static_cast<uint64_t>(label.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    st.update_u64_le(static_cast<uint64_t>(values.size()));
    for (const ExtField& x : values) {
        st.update_u64_le(x.c0.v);
        st.update_u64_le(x.c1.v);
        st.update_u64_le(x.c2.v);
    }
    state_ = st.finalize_256();
}

Fp Transcript::squeeze_fp(std::string_view label) {
    Blake2bState out_st;
    out_st.init(64);
    out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    out_st.update(state_);
    out_st.update_u8(OP_SQUEEZE_FP);
    out_st.update_u64_le(static_cast<uint64_t>(label.size()));
    out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    out_st.update_u64_le(0ULL);
    const Digest512 raw = out_st.finalize_512();

    // Ratchet state
    Blake2bState nxt;
    nxt.init(32);
    nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
    nxt.update(state_);
    nxt.update_u8(OP_SQUEEZE_FP);
    nxt.update_u64_le(static_cast<uint64_t>(label.size()));
    nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    nxt.update_u8(0xFF);
    state_ = nxt.finalize_256();

    return reduce_512_mod_p(raw);
}

ExtField Transcript::squeeze_ext(std::string_view label) {
    Fp limbs[3];
    for (uint64_t i = 0; i < 3; ++i) {
        Blake2bState out_st;
        out_st.init(64);
        out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
        out_st.update(state_);
        out_st.update_u8(OP_SQUEEZE_EXT);
        out_st.update_u64_le(static_cast<uint64_t>(label.size()));
        out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
        out_st.update_u64_le(i);
        limbs[i] = reduce_512_mod_p(out_st.finalize_512());
    }

    Blake2bState nxt;
    nxt.init(32);
    nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
    nxt.update(state_);
    nxt.update_u8(OP_SQUEEZE_EXT);
    nxt.update_u64_le(static_cast<uint64_t>(label.size()));
    nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    nxt.update_u8(0xFF);
    state_ = nxt.finalize_256();

    return ExtField(limbs[0], limbs[1], limbs[2]);
}

std::vector<ExtField> Transcript::squeeze_ext_vec(std::string_view label, size_t count) {
    std::vector<ExtField> out(count);
    for (size_t i = 0; i < count; ++i) {
        Fp limbs[3];
        for (uint64_t limb = 0; limb < 3; ++limb) {
            Blake2bState out_st;
            out_st.init(64);
            out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
            out_st.update(state_);
            out_st.update_u8(OP_SQUEEZE_EXT_VEC);
            out_st.update_u64_le(static_cast<uint64_t>(label.size()));
            out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
            out_st.update_u64_le(static_cast<uint64_t>(count));
            out_st.update_u64_le(static_cast<uint64_t>(3 * i + limb));
            limbs[limb] = reduce_512_mod_p(out_st.finalize_512());
        }
        out[i] = ExtField(limbs[0], limbs[1], limbs[2]);
    }

    Blake2bState nxt;
    nxt.init(32);
    nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
    nxt.update(state_);
    nxt.update_u8(OP_SQUEEZE_EXT_VEC);
    nxt.update_u64_le(static_cast<uint64_t>(label.size()));
    nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    nxt.update_u64_le(static_cast<uint64_t>(count));
    nxt.update_u8(0xFF);
    state_ = nxt.finalize_256();

    return out;
}

uint64_t Transcript::squeeze_u64(std::string_view label) {
    Blake2bState out_st;
    out_st.init(32);
    out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    out_st.update(state_);
    out_st.update_u8(OP_SQUEEZE_U64);
    out_st.update_u64_le(static_cast<uint64_t>(label.size()));
    out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    out_st.update_u64_le(0ULL);
    const Digest256 raw = out_st.finalize_256();

    Blake2bState nxt;
    nxt.init(32);
    nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
    nxt.update(state_);
    nxt.update_u8(OP_SQUEEZE_U64);
    nxt.update_u64_le(static_cast<uint64_t>(label.size()));
    nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    nxt.update_u8(0xFF);
    state_ = nxt.finalize_256();

    return load_u64_le(raw.data());
}

std::vector<uint64_t> Transcript::squeeze_distinct_indices(std::string_view label,
                                                           uint64_t n_code, uint32_t q) {
    if (q == 0) {
        // Still ratchet state deterministically
        Blake2bState nxt;
        nxt.init(32);
        nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
        nxt.update(state_);
        nxt.update_u8(OP_SQUEEZE_INDICES);
        nxt.update_u64_le(static_cast<uint64_t>(label.size()));
        nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
        nxt.update_u64_le(n_code);
        nxt.update_u32_le(q);
        nxt.update_u8(0xFF);
        state_ = nxt.finalize_256();
        return {};
    }
    if (n_code == 0 || static_cast<uint64_t>(q) > n_code) {
        throw std::invalid_argument("squeeze_distinct_indices: invalid n_code or q > n_code");
    }

    // Rejection threshold for exact zero-bias uniform sampling in [0, n_code):
    // r = 2^64 mod n_code = (0 - n_code) % n_code; reject u >= 2^64 - r (when r != 0).
    const bool pow2 = is_pow2_u64(n_code);
    const uint64_t mask = n_code - 1ULL;
    const uint64_t rem = pow2 ? 0ULL : ((0ULL - n_code) % n_code);
    const uint64_t reject_start = (rem == 0ULL) ? 0ULL : (0ULL - rem);

    std::vector<uint64_t> result;
    result.reserve(q);
    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(q) * 2);

    uint64_t ctr = 0;
    while (result.size() < q) {
        Blake2bState st;
        st.init(32);
        st.update_u8(DOMAIN_TAG_TRANSCRIPT);
        st.update(state_);
        st.update_u8(OP_SQUEEZE_INDICES);
        st.update_u64_le(static_cast<uint64_t>(label.size()));
        st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
        st.update_u64_le(n_code);
        st.update_u32_le(q);
        st.update_u64_le(ctr++);
        const Digest256 block = st.finalize_256();

        for (int w = 0; w < 4 && result.size() < q; ++w) {
            const uint64_t u = load_u64_le(block.data() + 8 * w);
            uint64_t cand = 0;
            if (pow2) {
                cand = u & mask;
            } else {
                if (rem != 0ULL && u >= reject_start) {
                    continue;
                }
                cand = u % n_code;
            }
            if (seen.insert(cand).second) {
                result.push_back(cand);
            }
        }
    }

    // Ratchet state
    Blake2bState nxt;
    nxt.init(32);
    nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
    nxt.update(state_);
    nxt.update_u8(OP_SQUEEZE_INDICES);
    nxt.update_u64_le(static_cast<uint64_t>(label.size()));
    nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    nxt.update_u64_le(n_code);
    nxt.update_u32_le(q);
    nxt.update_u8(0xFF);
    state_ = nxt.finalize_256();

    return result;
}

Digest256 Transcript::derive_pow_seed(std::string_view label, uint32_t pow_bits) const {
    Blake2bState st;
    st.init(32);
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    st.update(state_);
    st.update_u8(OP_POW_SEED);
    st.update_u64_le(static_cast<uint64_t>(label.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    st.update_u32_le(pow_bits);
    return st.finalize_256();
}

void Transcript::absorb_pow_nonce(std::string_view label, uint32_t pow_bits, uint64_t nonce) {
    uint8_t payload[12];
    store_u32_le(payload, pow_bits);
    store_u64_le(payload + 4, nonce);
    absorb_tagged(OP_POW_ABSORB, label, payload);
}

uint64_t Transcript::grind_pow(std::string_view label, uint32_t pow_bits, bool prefer_cuda) {
    if (pow_bits > 32U) {
        throw std::invalid_argument("Transcript::grind_pow: pow_bits must be <= 32");
    }
    const Digest256 pow_seed = derive_pow_seed(label, pow_bits);
    uint64_t nonce = 0ULL;
    if (pow_bits > 0U) {
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && is_cuda_available()) {
            nonce = cuda::cuda_grind_pow(pow_seed, pow_bits);
        } else {
            nonce = cpu_grind_pow(pow_seed, pow_bits);
        }
#else
        (void)prefer_cuda;
        nonce = cpu_grind_pow(pow_seed, pow_bits);
#endif
    }
    absorb_pow_nonce(label, pow_bits, nonce);
    return nonce;
}

bool Transcript::verify_pow(std::string_view label, uint32_t pow_bits, uint64_t nonce) {
    if (pow_bits > 32U) {
        return false;
    }
    if (pow_bits == 0U) {
        if (nonce != 0ULL) {
            return false;
        }
        absorb_pow_nonce(label, 0U, 0ULL);
        return true;
    }
    const Digest256 pow_seed = derive_pow_seed(label, pow_bits);
    uint8_t msg[41];
    msg[0] = DOMAIN_TAG_POW_WORK;
    std::memcpy(msg + 1, pow_seed.data(), 32);
    store_u64_le(msg + 33, nonce);
    const Digest256 digest = blake2b_256(msg);
    const bool ok = (count_leading_zero_bits(digest) >= pow_bits);
    if (ok) {
        absorb_pow_nonce(label, pow_bits, nonce);
    }
    return ok;
}

}  // namespace archzkp
