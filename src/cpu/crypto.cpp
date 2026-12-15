#include "archzkp/crypto/crypto.hpp"

#include "archzkp/common/tier_config.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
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

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32U - n));
}

// ============================================================================
// BLAKE3-256 Official Specification Primitives & AVX2/AVX-512 SIMD Batches
// ============================================================================

constexpr uint32_t BLAKE3_IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

constexpr uint8_t BLAKE3_MSG_SCHEDULE[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

constexpr size_t BLAKE3_BLOCK_LEN = 64;
constexpr size_t BLAKE3_CHUNK_LEN = 1024;

constexpr uint32_t BLAKE3_FLAG_CHUNK_START = 1U << 0;
constexpr uint32_t BLAKE3_FLAG_CHUNK_END = 1U << 1;
constexpr uint32_t BLAKE3_FLAG_PARENT = 1U << 2;
constexpr uint32_t BLAKE3_FLAG_ROOT = 1U << 3;
constexpr uint32_t BLAKE3_FLAG_KEYED_HASH = 1U << 4;

inline void blake3_g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                     uint32_t mx, uint32_t my) noexcept {
    a = a + b + mx;
    d = rotr32(d ^ a, 16);
    c = c + d;
    b = rotr32(b ^ c, 12);
    a = a + b + my;
    d = rotr32(d ^ a, 8);
    c = c + d;
    b = rotr32(b ^ c, 7);
}

inline void blake3_compress_xof(const uint32_t cv[8],
                                const uint32_t m[16],
                                uint64_t counter,
                                uint32_t block_len,
                                uint32_t flags,
                                uint32_t out[16]) noexcept {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        static_cast<uint32_t>(counter),
        static_cast<uint32_t>(counter >> 32),
        block_len,
        flags,
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]]);
        blake3_g(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]]);
        blake3_g(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]]);
        blake3_g(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]]);
        blake3_g(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]]);
        blake3_g(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]]);
        blake3_g(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]]);
        blake3_g(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        out[i] = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

inline void blake3_compress_in_place(uint32_t cv[8],
                                     const uint32_t m[16],
                                     uint64_t counter,
                                     uint32_t block_len,
                                     uint32_t flags) noexcept {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        static_cast<uint32_t>(counter),
        static_cast<uint32_t>(counter >> 32),
        block_len,
        flags,
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]]);
        blake3_g(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]]);
        blake3_g(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]]);
        blake3_g(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]]);
        blake3_g(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]]);
        blake3_g(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]]);
        blake3_g(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]]);
        blake3_g(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        cv[i] = s[i] ^ s[i + 8];
    }
}

inline void blake3_parent_cv(const uint32_t left_cv[8],
                             const uint32_t right_cv[8],
                             const uint32_t key_words[8],
                             uint32_t flags,
                             uint32_t out_cv[8]) noexcept {
    uint32_t m[16];
    for (int i = 0; i < 8; ++i) {
        m[i] = left_cv[i];
        m[i + 8] = right_cv[i];
        out_cv[i] = key_words[i];
    }
    blake3_compress_in_place(out_cv, m, 0ULL, 64U, flags | BLAKE3_FLAG_PARENT);
}

void blake3_hash_salted_fp_column_scalar(const uint64_t* row_major_codewords,
                                         size_t m_rows,
                                         size_t n_cols,
                                         size_t col,
                                         const Salt128* salt_or_null,
                                         Digest256& out) noexcept {
    const bool has_salt = (salt_or_null != nullptr);
    const size_t total_u64 = m_rows + (has_salt ? 2ULL : 0ULL);
    const size_t num_full_blocks = total_u64 / 8ULL;
    const size_t rem_u64 = total_u64 % 8ULL;

    uint64_t s0 = 0ULL;
    uint64_t s1 = 0ULL;
    if (has_salt) {
        s0 = load_u64_le(salt_or_null->data());
        s1 = load_u64_le(salt_or_null->data() + 8);
    }

    auto load_v = [&](size_t idx) noexcept -> uint64_t {
        if (has_salt) {
            if (idx == 0) return s0;
            if (idx == 1) return s1;
            return row_major_codewords[(idx - 2ULL) * n_cols + col];
        }
        return row_major_codewords[idx * n_cols + col];
    };

    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = BLAKE3_IV[i];
    uint32_t cv_stack[54][8];
    uint32_t cv_stack_len = 0U;
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t carry = 0U;  // Leading 0x00 Merkle leaf domain tag

    for (size_t b = 0; b < num_full_blocks; ++b) {
        uint32_t m[16];
        const size_t base = b * 8ULL;
        for (size_t k = 0; k < 8; ++k) {
            const uint64_t x = load_v(base + k);
            const uint32_t lo = static_cast<uint32_t>(x);
            const uint32_t hi = static_cast<uint32_t>(x >> 32);
            m[2 * k] = carry | (lo << 8);
            m[2 * k + 1] = (lo >> 24) | (hi << 8);
            carry = hi >> 24;
        }
        uint32_t flags = (block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
        if (block_in_chunk == 15U) {
            flags |= BLAKE3_FLAG_CHUNK_END;
        }
        blake3_compress_in_place(cv, m, chunk_counter, 64U, flags);
        if (block_in_chunk == 15U) {
            ++chunk_counter;
            uint64_t total_chunks = chunk_counter;
            while ((total_chunks & 1ULL) == 0ULL) {
                --cv_stack_len;
                uint32_t parent[8];
                blake3_parent_cv(cv_stack[cv_stack_len], cv, BLAKE3_IV, 0U, parent);
                for (int i = 0; i < 8; ++i) cv[i] = parent[i];
                total_chunks >>= 1ULL;
            }
            for (int i = 0; i < 8; ++i) cv_stack[cv_stack_len][i] = cv[i];
            ++cv_stack_len;
            for (int i = 0; i < 8; ++i) cv[i] = BLAKE3_IV[i];
            block_in_chunk = 0U;
        } else {
            ++block_in_chunk;
        }
    }

    uint32_t m[16] = {};
    const size_t rem_base = num_full_blocks * 8ULL;
    for (size_t k = 0; k < rem_u64; ++k) {
        const uint64_t x = load_v(rem_base + k);
        const uint32_t lo = static_cast<uint32_t>(x);
        const uint32_t hi = static_cast<uint32_t>(x >> 32);
        m[2 * k] = carry | (lo << 8);
        m[2 * k + 1] = (lo >> 24) | (hi << 8);
        carry = hi >> 24;
    }
    m[2 * rem_u64] = carry;

    const uint32_t last_flags =
        ((block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) |
        BLAKE3_FLAG_CHUNK_END |
        ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
    blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(1ULL + 8ULL * rem_u64), last_flags);

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        uint32_t pm[16];
        for (int i = 0; i < 8; ++i) {
            pm[i] = cv_stack[cv_stack_len][i];
            pm[i + 8] = cv[i];
            cv[i] = BLAKE3_IV[i];
        }
        const uint32_t pflags = BLAKE3_FLAG_PARENT | ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
        blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
    }

    for (int i = 0; i < 8; ++i) {
        store_u32_le(out.data() + 4 * i, cv[i]);
    }
}

inline Fp reduce_512_u32_words_mod_p(const uint32_t words[16]) noexcept {
    constexpr Fp eps = Fp::from_raw_unchecked(GOLDILOCKS_EPS);
    auto w64 = [&](int k) noexcept -> uint64_t {
        return static_cast<uint64_t>(words[2 * k]) |
               (static_cast<uint64_t>(words[2 * k + 1]) << 32);
    };
    Fp acc = Fp(w64(7));
    for (int k = 6; k >= 0; --k) {
        acc = acc * eps + Fp(w64(k));
    }
    return acc;
}

inline Digest256 blake3_256_single_chunk(const uint8_t* data, size_t len) noexcept {
    uint32_t cv[8] = {
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        BLAKE3_IV[4], BLAKE3_IV[5], BLAKE3_IV[6], BLAKE3_IV[7],
    };
    size_t off = 0;
    uint32_t blocks_compressed = 0U;
    while (len - off > 64) {
        uint32_t m[16];
        for (int i = 0; i < 16; ++i) {
            m[i] = load_u32_le(data + off + 4 * i);
        }
        const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
        blake3_compress_in_place(cv, m, 0ULL, 64U, start_flag);
        ++blocks_compressed;
        off += 64;
    }
    uint8_t tail[64] = {};
    const size_t rem = len - off;
    if (rem > 0) {
        std::memcpy(tail, data + off, rem);
    }
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
        m[i] = load_u32_le(tail + 4 * i);
    }
    const uint32_t last_flags =
        ((blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) |
        BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT;
    blake3_compress_in_place(cv, m, 0ULL, static_cast<uint32_t>(rem), last_flags);
    Digest256 out{};
    for (int i = 0; i < 8; ++i) {
        store_u32_le(out.data() + 4 * i, cv[i]);
    }
    return out;
}

inline void transcript_compress_shared_prefix(const uint8_t* prefix,
                                              size_t prefix_len,
                                              uint32_t cv[8],
                                              uint32_t& blocks_compressed,
                                              uint8_t rem_buf[64],
                                              size_t& rem_len) noexcept {
    for (int i = 0; i < 8; ++i) cv[i] = BLAKE3_IV[i];
    size_t off = 0;
    blocks_compressed = 0U;
    while (prefix_len - off >= 64) {
        uint32_t m[16];
        for (int i = 0; i < 16; ++i) {
            m[i] = load_u32_le(prefix + off + 4 * i);
        }
        const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
        blake3_compress_in_place(cv, m, 0ULL, 64U, start_flag);
        ++blocks_compressed;
        off += 64;
    }
    rem_len = prefix_len - off;
    std::memset(rem_buf, 0, 64);
    if (rem_len > 0) {
        std::memcpy(rem_buf, prefix + off, rem_len);
    }
}

inline Digest256 transcript_finalize_256_suffix_1(const uint32_t base_cv[8],
                                                  uint32_t blocks_compressed,
                                                  const uint8_t rem_buf[64],
                                                  size_t rem_len,
                                                  uint8_t tag_byte) noexcept {
    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = base_cv[i];
    uint8_t block[64];
    std::memcpy(block, rem_buf, 64);
    block[rem_len] = tag_byte;
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = load_u32_le(block + 4 * i);
    const uint32_t flags =
        ((blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) |
        BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT;
    blake3_compress_in_place(cv, m, 0ULL, static_cast<uint32_t>(rem_len + 1), flags);
    Digest256 out{};
    for (int i = 0; i < 8; ++i) store_u32_le(out.data() + 4 * i, cv[i]);
    return out;
}

inline Fp transcript_finalize_xof_u64_scalar(const uint32_t base_cv[8],
                                             uint32_t blocks_compressed,
                                             const uint8_t rem_buf[64],
                                             size_t rem_len,
                                             uint64_t idx) noexcept {
    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = base_cv[i];
    const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
    uint32_t words[16];
    if (rem_len <= 56) {
        uint8_t block[64];
        std::memcpy(block, rem_buf, 64);
        store_u64_le(block + rem_len, idx);
        uint32_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = load_u32_le(block + 4 * i);
        blake3_compress_xof(cv, m, 0ULL, static_cast<uint32_t>(rem_len + 8),
                            start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT, words);
    } else {
        const size_t first_part = 64 - rem_len;
        const size_t second_part = 8 - first_part;
        uint8_t b0[64];
        uint8_t b1[64] = {};
        uint8_t idx_le[8];
        store_u64_le(idx_le, idx);
        std::memcpy(b0, rem_buf, rem_len);
        std::memcpy(b0 + rem_len, idx_le, first_part);
        std::memcpy(b1, idx_le + first_part, second_part);
        uint32_t m0[16], m1[16];
        for (int i = 0; i < 16; ++i) {
            m0[i] = load_u32_le(b0 + 4 * i);
            m1[i] = load_u32_le(b1 + 4 * i);
        }
        blake3_compress_in_place(cv, m0, 0ULL, 64U, start_flag);
        blake3_compress_xof(cv, m1, 0ULL, static_cast<uint32_t>(second_part),
                            BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT, words);
    }
    return reduce_512_u32_words_mod_p(words);
}

inline Digest256 transcript_finalize_256_u64_scalar(const uint32_t base_cv[8],
                                                    uint32_t blocks_compressed,
                                                    const uint8_t rem_buf[64],
                                                    size_t rem_len,
                                                    uint64_t idx) noexcept {
    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = base_cv[i];
    const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
    if (rem_len <= 56) {
        uint8_t block[64];
        std::memcpy(block, rem_buf, 64);
        store_u64_le(block + rem_len, idx);
        uint32_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = load_u32_le(block + 4 * i);
        blake3_compress_in_place(cv, m, 0ULL, static_cast<uint32_t>(rem_len + 8),
                                 start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);
    } else {
        const size_t first_part = 64 - rem_len;
        const size_t second_part = 8 - first_part;
        uint8_t b0[64];
        uint8_t b1[64] = {};
        uint8_t idx_le[8];
        store_u64_le(idx_le, idx);
        std::memcpy(b0, rem_buf, rem_len);
        std::memcpy(b0 + rem_len, idx_le, first_part);
        std::memcpy(b1, idx_le + first_part, second_part);
        uint32_t m0[16], m1[16];
        for (int i = 0; i < 16; ++i) {
            m0[i] = load_u32_le(b0 + 4 * i);
            m1[i] = load_u32_le(b1 + 4 * i);
        }
        blake3_compress_in_place(cv, m0, 0ULL, 64U, start_flag);
        blake3_compress_in_place(cv, m1, 0ULL, static_cast<uint32_t>(second_part),
                                 BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);
    }
    Digest256 out{};
    for (int i = 0; i < 8; ++i) store_u32_le(out.data() + 4 * i, cv[i]);
    return out;
}

#if defined(__AVX2__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)))
#define ARCHZKP_HAS_AVX2_IMPL 1
#if defined(__AVX2__)
#define ARCHZKP_TARGET_AVX2
#else
#define ARCHZKP_TARGET_AVX2 __attribute__((target("avx2")))
#endif

ARCHZKP_TARGET_AVX2 inline void blake3_g_avx2(__m256i& a, __m256i& b, __m256i& c, __m256i& d,
                                              __m256i mx, __m256i my,
                                              __m256i shuf16, __m256i shuf8) noexcept {
    a = _mm256_add_epi32(_mm256_add_epi32(a, b), mx);
    d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), shuf16);
    c = _mm256_add_epi32(c, d);
    __m256i t = _mm256_xor_si256(b, c);
    b = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
    a = _mm256_add_epi32(_mm256_add_epi32(a, b), my);
    d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), shuf8);
    c = _mm256_add_epi32(c, d);
    t = _mm256_xor_si256(b, c);
    b = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
}

ARCHZKP_TARGET_AVX2 inline void blake3_compress_avx2_8x(__m256i cv[8],
                                                        const __m256i m[16],
                                                        uint64_t counter,
                                                        uint32_t block_len,
                                                        uint32_t flags) noexcept {
    const __m256i shuf16 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i shuf8 = _mm256_setr_epi8(
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);

    __m256i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[0])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[1])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[2])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[3])),
        _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter))),
        _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter >> 32))),
        _mm256_set1_epi32(static_cast<int>(block_len)),
        _mm256_set1_epi32(static_cast<int>(flags)),
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g_avx2(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]], shuf16, shuf8);
        blake3_g_avx2(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]], shuf16, shuf8);
        blake3_g_avx2(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]], shuf16, shuf8);
        blake3_g_avx2(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]], shuf16, shuf8);
        blake3_g_avx2(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]], shuf16, shuf8);
        blake3_g_avx2(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]], shuf16, shuf8);
        blake3_g_avx2(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]], shuf16, shuf8);
        blake3_g_avx2(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]], shuf16, shuf8);
    }

    for (int i = 0; i < 8; ++i) {
        cv[i] = _mm256_xor_si256(s[i], s[i + 8]);
    }
}

ARCHZKP_TARGET_AVX2 inline void blake3_compress_xof_avx2_8x(const __m256i cv[8],
                                                            const __m256i m[16],
                                                            __m256i ctr_lo,
                                                            __m256i ctr_hi,
                                                            __m256i block_len,
                                                            __m256i flags,
                                                            __m256i out[16]) noexcept {
    const __m256i shuf16 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i shuf8 = _mm256_setr_epi8(
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);

    __m256i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[0])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[1])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[2])),
        _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[3])),
        ctr_lo,
        ctr_hi,
        block_len,
        flags,
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g_avx2(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]], shuf16, shuf8);
        blake3_g_avx2(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]], shuf16, shuf8);
        blake3_g_avx2(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]], shuf16, shuf8);
        blake3_g_avx2(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]], shuf16, shuf8);
        blake3_g_avx2(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]], shuf16, shuf8);
        blake3_g_avx2(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]], shuf16, shuf8);
        blake3_g_avx2(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]], shuf16, shuf8);
        blake3_g_avx2(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]], shuf16, shuf8);
    }

    for (int i = 0; i < 8; ++i) {
        out[i] = _mm256_xor_si256(s[i], s[i + 8]);
        out[i + 8] = _mm256_xor_si256(s[i + 8], cv[i]);
    }
}

ARCHZKP_TARGET_AVX2 inline void avx2_transpose_8x8(const __m256i in[8], __m256i out[8]) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(in[0], in[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(in[0], in[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(in[2], in[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(in[2], in[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(in[4], in[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(in[4], in[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(in[6], in[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(in[6], in[7]);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    out[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    out[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    out[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    out[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    out[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    out[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    out[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    out[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

ARCHZKP_TARGET_AVX2 inline void blake3_merkle_nodes_avx2_8x_core(const __m256i L[8],
                                                                 const __m256i R[8],
                                                                 Digest256* parents) noexcept {
    __m256i m[16];
    m[0] = _mm256_or_si256(_mm256_set1_epi32(0x01), _mm256_slli_epi32(L[0], 8));
    for (int w = 1; w < 8; ++w) {
        m[w] = _mm256_or_si256(_mm256_srli_epi32(L[w - 1], 24), _mm256_slli_epi32(L[w], 8));
    }
    m[8] = _mm256_or_si256(_mm256_srli_epi32(L[7], 24), _mm256_slli_epi32(R[0], 8));
    for (int w = 1; w < 8; ++w) {
        m[8 + w] = _mm256_or_si256(_mm256_srli_epi32(R[w - 1], 24), _mm256_slli_epi32(R[w], 8));
    }

    __m256i cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[i]));
    blake3_compress_avx2_8x(cv, m, 0ULL, 64U, BLAKE3_FLAG_CHUNK_START);

    const __m256i zero = _mm256_setzero_si256();
    __m256i m2[16];
    m2[0] = _mm256_srli_epi32(R[7], 24);
    for (int i = 1; i < 16; ++i) m2[i] = zero;
    blake3_compress_avx2_8x(cv, m2, 0ULL, 1U, BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);

    __m256i out_vecs[8];
    avx2_transpose_8x8(cv, out_vecs);
    for (int lane = 0; lane < 8; ++lane) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(parents[lane].data()), out_vecs[lane]);
    }
}

ARCHZKP_TARGET_AVX2 void blake3_merkle_nodes_avx2_8x(const Digest256* children, Digest256* parents) noexcept {
    __m256i raw_l[8], raw_r[8], L[8], R[8];
    for (int lane = 0; lane < 8; ++lane) {
        raw_l[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(children[2 * lane].data()));
        raw_r[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(children[2 * lane + 1].data()));
    }
    avx2_transpose_8x8(raw_l, L);
    avx2_transpose_8x8(raw_r, R);
    blake3_merkle_nodes_avx2_8x_core(L, R, parents);
}

ARCHZKP_TARGET_AVX2 void blake3_merkle_nodes_split_avx2_8x(const Digest256* left,
                                                           const Digest256* right,
                                                           Digest256* parents) noexcept {
    __m256i raw_l[8], raw_r[8], L[8], R[8];
    for (int lane = 0; lane < 8; ++lane) {
        raw_l[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left[lane].data()));
        raw_r[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right[lane].data()));
    }
    avx2_transpose_8x8(raw_l, L);
    avx2_transpose_8x8(raw_r, R);
    blake3_merkle_nodes_avx2_8x_core(L, R, parents);
}

ARCHZKP_TARGET_AVX2 inline void load_v8_avx2(const uint64_t* row_major_codewords,
                                             size_t n_cols,
                                             size_t col_base,
                                             bool has_salt,
                                             const uint64_t s0[8],
                                             const uint64_t s1[8],
                                             size_t idx,
                                             __m256i& lo_out,
                                             __m256i& hi_out) noexcept {
    alignas(32) uint32_t lo_arr[8];
    alignas(32) uint32_t hi_arr[8];
    if (has_salt && idx < 2ULL) {
        const uint64_t* src = (idx == 0ULL) ? s0 : s1;
        for (int lane = 0; lane < 8; ++lane) {
            lo_arr[lane] = static_cast<uint32_t>(src[lane]);
            hi_arr[lane] = static_cast<uint32_t>(src[lane] >> 32);
        }
    } else {
        const size_t row = has_salt ? (idx - 2ULL) : idx;
        const uint64_t* row_ptr = row_major_codewords + row * n_cols + col_base;
        for (int lane = 0; lane < 8; ++lane) {
            const uint64_t x = row_ptr[lane];
            lo_arr[lane] = static_cast<uint32_t>(x);
            hi_arr[lane] = static_cast<uint32_t>(x >> 32);
        }
    }
    lo_out = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo_arr));
    hi_out = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi_arr));
}

ARCHZKP_TARGET_AVX2 void blake3_hash_salted_fp_columns_avx2_8x(const uint64_t* row_major_codewords,
                                                               size_t m_rows,
                                                               size_t n_cols,
                                                               size_t col_base,
                                                               const Salt128* salts_or_null,
                                                               Digest256* leaves_out) noexcept {
    const bool has_salt = (salts_or_null != nullptr);
    const size_t total_u64 = m_rows + (has_salt ? 2ULL : 0ULL);
    const size_t num_full_blocks = total_u64 / 8ULL;
    const size_t rem_u64 = total_u64 % 8ULL;

    uint64_t s0[8] = {};
    uint64_t s1[8] = {};
    if (has_salt) {
        for (int lane = 0; lane < 8; ++lane) {
            s0[lane] = load_u64_le(salts_or_null[col_base + lane].data());
            s1[lane] = load_u64_le(salts_or_null[col_base + lane].data() + 8);
        }
    }

    __m256i iv[8];
    __m256i cv[8];
    for (int i = 0; i < 8; ++i) {
        iv[i] = _mm256_set1_epi32(static_cast<int>(BLAKE3_IV[i]));
        cv[i] = iv[i];
    }
    alignas(32) __m256i cv_stack[54][8];
    uint32_t cv_stack_len = 0U;
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    __m256i carry = _mm256_setzero_si256();

    for (size_t b = 0; b < num_full_blocks; ++b) {
        __m256i m[16];
        const size_t base = b * 8ULL;
        for (size_t k = 0; k < 8; ++k) {
            __m256i lo, hi;
            load_v8_avx2(row_major_codewords, n_cols, col_base, has_salt, s0, s1, base + k, lo, hi);
            m[2 * k] = _mm256_or_si256(carry, _mm256_slli_epi32(lo, 8));
            m[2 * k + 1] = _mm256_or_si256(_mm256_srli_epi32(lo, 24), _mm256_slli_epi32(hi, 8));
            carry = _mm256_srli_epi32(hi, 24);
        }
        uint32_t flags = (block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
        if (block_in_chunk == 15U) flags |= BLAKE3_FLAG_CHUNK_END;
        blake3_compress_avx2_8x(cv, m, chunk_counter, 64U, flags);

        if (block_in_chunk == 15U) {
            ++chunk_counter;
            uint64_t total_chunks = chunk_counter;
            while ((total_chunks & 1ULL) == 0ULL) {
                --cv_stack_len;
                __m256i pm[16];
                for (int i = 0; i < 8; ++i) {
                    pm[i] = cv_stack[cv_stack_len][i];
                    pm[i + 8] = cv[i];
                    cv[i] = iv[i];
                }
                blake3_compress_avx2_8x(cv, pm, 0ULL, 64U, BLAKE3_FLAG_PARENT);
                total_chunks >>= 1ULL;
            }
            for (int i = 0; i < 8; ++i) cv_stack[cv_stack_len][i] = cv[i];
            ++cv_stack_len;
            for (int i = 0; i < 8; ++i) cv[i] = iv[i];
            block_in_chunk = 0U;
        } else {
            ++block_in_chunk;
        }
    }

    const __m256i zero = _mm256_setzero_si256();
    __m256i m[16];
    for (int i = 0; i < 16; ++i) m[i] = zero;
    const size_t rem_base = num_full_blocks * 8ULL;
    for (size_t k = 0; k < rem_u64; ++k) {
        __m256i lo, hi;
        load_v8_avx2(row_major_codewords, n_cols, col_base, has_salt, s0, s1, rem_base + k, lo, hi);
        m[2 * k] = _mm256_or_si256(carry, _mm256_slli_epi32(lo, 8));
        m[2 * k + 1] = _mm256_or_si256(_mm256_srli_epi32(lo, 24), _mm256_slli_epi32(hi, 8));
        carry = _mm256_srli_epi32(hi, 24);
    }
    m[2 * rem_u64] = carry;

    const uint32_t last_flags =
        ((block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) |
        BLAKE3_FLAG_CHUNK_END |
        ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
    blake3_compress_avx2_8x(cv, m, chunk_counter, static_cast<uint32_t>(1ULL + 8ULL * rem_u64), last_flags);

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        __m256i pm[16];
        for (int i = 0; i < 8; ++i) {
            pm[i] = cv_stack[cv_stack_len][i];
            pm[i + 8] = cv[i];
            cv[i] = iv[i];
        }
        const uint32_t pflags = BLAKE3_FLAG_PARENT | ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
        blake3_compress_avx2_8x(cv, pm, 0ULL, 64U, pflags);
    }

    alignas(32) uint32_t out_words[8][8];
    for (int w = 0; w < 8; ++w) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_words[w]), cv[w]);
    }
    for (int lane = 0; lane < 8; ++lane) {
        for (int w = 0; w < 8; ++w) {
            store_u32_le(leaves_out[col_base + lane].data() + 4 * w, out_words[w][lane]);
        }
    }
}

ARCHZKP_TARGET_AVX2 void transcript_squeeze_ext_avx2_4x(const uint32_t base_cv[8],
                                                        uint32_t blocks_compressed,
                                                        const uint8_t rem_buf[64],
                                                        size_t rem_len,
                                                        Fp limbs_out[3],
                                                        Digest256& next_state) noexcept {
    const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
    __m256i cv_v[8];
    for (int i = 0; i < 8; ++i) {
        cv_v[i] = _mm256_set1_epi32(static_cast<int>(base_cv[i]));
    }
    const __m256i zero = _mm256_setzero_si256();

    if (rem_len <= 56) {
        uint8_t b[4][64] = {};
        for (int lane = 0; lane < 4; ++lane) {
            if (rem_len > 0) std::memcpy(b[lane], rem_buf, rem_len);
        }
        store_u64_le(b[0] + rem_len, 0ULL);
        store_u64_le(b[1] + rem_len, 1ULL);
        store_u64_le(b[2] + rem_len, 2ULL);
        b[3][rem_len] = 0xFFU;

        __m256i m[16];
        for (int w = 0; w < 16; ++w) {
            m[w] = _mm256_setr_epi32(
                static_cast<int>(load_u32_le(b[0] + 4 * w)),
                static_cast<int>(load_u32_le(b[1] + 4 * w)),
                static_cast<int>(load_u32_le(b[2] + 4 * w)),
                static_cast<int>(load_u32_le(b[3] + 4 * w)),
                0, 0, 0, 0);
        }
        const int len_limb = static_cast<int>(rem_len + 8);
        const int len_ratchet = static_cast<int>(rem_len + 1);
        const __m256i blen = _mm256_setr_epi32(len_limb, len_limb, len_limb, len_ratchet, 0, 0, 0, 0);
        const __m256i flg = _mm256_set1_epi32(
            static_cast<int>(start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));

        __m256i out_v[16];
        blake3_compress_xof_avx2_8x(cv_v, m, zero, zero, blen, flg, out_v);

        alignas(32) uint32_t words[16][8];
        for (int w = 0; w < 16; ++w) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(words[w]), out_v[w]);
        }
        for (int lane = 0; lane < 3; ++lane) {
            uint32_t lw[16];
            for (int w = 0; w < 16; ++w) lw[w] = words[w][lane];
            limbs_out[lane] = reduce_512_u32_words_mod_p(lw);
        }
        for (int w = 0; w < 8; ++w) {
            store_u32_le(next_state.data() + 4 * w, words[w][3]);
        }
    } else {
        // 57 <= rem_len <= 63: lanes 0..2 span 2 blocks, lane 3 (ratchet) fits in 1 block.
        uint8_t b0[4][64] = {};
        uint8_t b1[3][64] = {};
        const size_t first_part = 64 - rem_len;
        const size_t second_part = 8 - first_part;
        for (int lane = 0; lane < 4; ++lane) {
            std::memcpy(b0[lane], rem_buf, rem_len);
        }
        for (int lane = 0; lane < 3; ++lane) {
            uint8_t idx_le[8];
            store_u64_le(idx_le, static_cast<uint64_t>(lane));
            std::memcpy(b0[lane] + rem_len, idx_le, first_part);
            std::memcpy(b1[lane], idx_le + first_part, second_part);
        }
        b0[3][rem_len] = 0xFFU;

        __m256i m0[16];
        for (int w = 0; w < 16; ++w) {
            m0[w] = _mm256_setr_epi32(
                static_cast<int>(load_u32_le(b0[0] + 4 * w)),
                static_cast<int>(load_u32_le(b0[1] + 4 * w)),
                static_cast<int>(load_u32_le(b0[2] + 4 * w)),
                static_cast<int>(load_u32_le(b0[3] + 4 * w)),
                0, 0, 0, 0);
        }
        const int len_ratchet = static_cast<int>(rem_len + 1);
        const __m256i blen0 = _mm256_setr_epi32(64, 64, 64, len_ratchet, 0, 0, 0, 0);
        const int f_cont = static_cast<int>(start_flag);
        const int f_done = static_cast<int>(start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);
        const __m256i flg0 = _mm256_setr_epi32(f_cont, f_cont, f_cont, f_done, 0, 0, 0, 0);

        __m256i out0[16];
        blake3_compress_xof_avx2_8x(cv_v, m0, zero, zero, blen0, flg0, out0);

        alignas(32) uint32_t st_words[8][8];
        for (int w = 0; w < 8; ++w) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(st_words[w]), out0[w]);
            store_u32_le(next_state.data() + 4 * w, st_words[w][3]);
            cv_v[w] = out0[w];
        }

        __m256i m1[16];
        for (int w = 0; w < 16; ++w) {
            m1[w] = _mm256_setr_epi32(
                static_cast<int>(load_u32_le(b1[0] + 4 * w)),
                static_cast<int>(load_u32_le(b1[1] + 4 * w)),
                static_cast<int>(load_u32_le(b1[2] + 4 * w)),
                0, 0, 0, 0, 0);
        }
        const __m256i blen1 = _mm256_set1_epi32(static_cast<int>(second_part));
        const __m256i flg1 = _mm256_set1_epi32(static_cast<int>(BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));
        __m256i out1[16];
        blake3_compress_xof_avx2_8x(cv_v, m1, zero, zero, blen1, flg1, out1);

        alignas(32) uint32_t words[16][8];
        for (int w = 0; w < 16; ++w) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(words[w]), out1[w]);
        }
        for (int lane = 0; lane < 3; ++lane) {
            uint32_t lw[16];
            for (int w = 0; w < 16; ++w) lw[w] = words[w][lane];
            limbs_out[lane] = reduce_512_u32_words_mod_p(lw);
        }
    }
}

ARCHZKP_TARGET_AVX2 void transcript_squeeze_limbs_avx2_8x(const uint32_t base_cv[8],
                                                          uint32_t blocks_compressed,
                                                          const uint8_t rem_buf[64],
                                                          size_t rem_len,
                                                          uint64_t k_base,
                                                          size_t n_valid,
                                                          Fp* limbs_out) noexcept {
    const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
    __m256i cv_v[8];
    for (int i = 0; i < 8; ++i) {
        cv_v[i] = _mm256_set1_epi32(static_cast<int>(base_cv[i]));
    }
    const __m256i zero = _mm256_setzero_si256();
    __m256i out_v[16];

    if (rem_len <= 56) {
        alignas(32) uint32_t m_arr[16][8];
        for (int w = 0; w < 16; ++w) {
            const uint32_t sw = load_u32_le(rem_buf + 4 * w);
            for (int lane = 0; lane < 8; ++lane) m_arr[w][lane] = sw;
        }
        uint8_t tmp[64];
        for (size_t lane = 0; lane < n_valid; ++lane) {
            std::memcpy(tmp, rem_buf, 64);
            store_u64_le(tmp + rem_len, k_base + static_cast<uint64_t>(lane));
            const size_t w_lo = rem_len >> 2U;
            const size_t w_hi = (rem_len + 7U) >> 2U;
            for (size_t w = w_lo; w <= w_hi; ++w) {
                m_arr[w][lane] = load_u32_le(tmp + 4 * w);
            }
        }
        __m256i m[16];
        for (int w = 0; w < 16; ++w) m[w] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m_arr[w]));
        const __m256i blen = _mm256_set1_epi32(static_cast<int>(rem_len + 8));
        const __m256i flg = _mm256_set1_epi32(
            static_cast<int>(start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));
        blake3_compress_xof_avx2_8x(cv_v, m, zero, zero, blen, flg, out_v);
    } else {
        const size_t first_part = 64 - rem_len;
        const size_t second_part = 8 - first_part;
        alignas(32) uint32_t m0_arr[16][8];
        alignas(32) uint32_t m1_arr[16][8] = {};
        for (int w = 0; w < 16; ++w) {
            const uint32_t sw = load_u32_le(rem_buf + 4 * w);
            for (int lane = 0; lane < 8; ++lane) m0_arr[w][lane] = sw;
        }
        for (size_t lane = 0; lane < n_valid; ++lane) {
            uint8_t b0[64];
            uint8_t b1[64] = {};
            std::memcpy(b0, rem_buf, rem_len);
            uint8_t idx_le[8];
            store_u64_le(idx_le, k_base + static_cast<uint64_t>(lane));
            std::memcpy(b0 + rem_len, idx_le, first_part);
            std::memcpy(b1, idx_le + first_part, second_part);
            for (size_t w = (rem_len >> 2U); w < 16; ++w) m0_arr[w][lane] = load_u32_le(b0 + 4 * w);
            m1_arr[0][lane] = load_u32_le(b1);
            m1_arr[1][lane] = load_u32_le(b1 + 4);
        }
        __m256i m0[16], m1[16];
        for (int w = 0; w < 16; ++w) {
            m0[w] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m0_arr[w]));
            m1[w] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m1_arr[w]));
        }
        blake3_compress_avx2_8x(cv_v, m0, 0ULL, 64U, start_flag);
        const __m256i blen1 = _mm256_set1_epi32(static_cast<int>(second_part));
        const __m256i flg1 = _mm256_set1_epi32(static_cast<int>(BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));
        blake3_compress_xof_avx2_8x(cv_v, m1, zero, zero, blen1, flg1, out_v);
    }

    alignas(32) uint32_t words[16][8];
    for (int w = 0; w < 16; ++w) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(words[w]), out_v[w]);
    }
    for (size_t lane = 0; lane < n_valid; ++lane) {
        uint32_t lw[16];
        for (int w = 0; w < 16; ++w) lw[w] = words[w][lane];
        limbs_out[lane] = reduce_512_u32_words_mod_p(lw);
    }
}
#endif  // ARCHZKP_HAS_AVX2_IMPL

#if defined(__AVX512F__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)))
#define ARCHZKP_HAS_AVX512_IMPL 1
#if defined(__AVX512F__)
#define ARCHZKP_TARGET_AVX512F
#else
#define ARCHZKP_TARGET_AVX512F __attribute__((target("avx512f")))
#endif

ARCHZKP_TARGET_AVX512F inline void blake3_g_avx512(__m512i& a, __m512i& b, __m512i& c, __m512i& d,
                                                   __m512i mx, __m512i my) noexcept {
    a = _mm512_add_epi32(_mm512_add_epi32(a, b), mx);
    d = _mm512_ror_epi32(_mm512_xor_si512(d, a), 16);
    c = _mm512_add_epi32(c, d);
    b = _mm512_ror_epi32(_mm512_xor_si512(b, c), 12);
    a = _mm512_add_epi32(_mm512_add_epi32(a, b), my);
    d = _mm512_ror_epi32(_mm512_xor_si512(d, a), 8);
    c = _mm512_add_epi32(c, d);
    b = _mm512_ror_epi32(_mm512_xor_si512(b, c), 7);
}

ARCHZKP_TARGET_AVX512F inline void blake3_compress_avx512_16x(__m512i cv[8],
                                                              const __m512i m[16],
                                                              uint64_t counter,
                                                              uint32_t block_len,
                                                              uint32_t flags) noexcept {
    __m512i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[0])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[1])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[2])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[3])),
        _mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter))),
        _mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter >> 32))),
        _mm512_set1_epi32(static_cast<int>(block_len)),
        _mm512_set1_epi32(static_cast<int>(flags)),
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g_avx512(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]]);
        blake3_g_avx512(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]]);
        blake3_g_avx512(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]]);
        blake3_g_avx512(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]]);
        blake3_g_avx512(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]]);
        blake3_g_avx512(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]]);
        blake3_g_avx512(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]]);
        blake3_g_avx512(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        cv[i] = _mm512_xor_si512(s[i], s[i + 8]);
    }
}

ARCHZKP_TARGET_AVX512F inline void blake3_compress_xof_avx512_16x(const __m512i cv[8],
                                                                  const __m512i m[16],
                                                                  __m512i ctr_lo,
                                                                  __m512i ctr_hi,
                                                                  __m512i block_len,
                                                                  __m512i flags,
                                                                  __m512i out[16]) noexcept {
    __m512i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[0])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[1])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[2])),
        _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[3])),
        ctr_lo,
        ctr_hi,
        block_len,
        flags,
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = BLAKE3_MSG_SCHEDULE[r];
        blake3_g_avx512(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]]);
        blake3_g_avx512(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]]);
        blake3_g_avx512(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]]);
        blake3_g_avx512(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]]);
        blake3_g_avx512(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]]);
        blake3_g_avx512(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]]);
        blake3_g_avx512(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]]);
        blake3_g_avx512(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        out[i] = _mm512_xor_si512(s[i], s[i + 8]);
        out[i + 8] = _mm512_xor_si512(s[i + 8], cv[i]);
    }
}

// Pure in-register AVX-512 16x8 transpose (zero scalar stack staging!).
// Input v[k] = [d[2k][0..7], d[2k+1][0..7]]; output out[w] holds word w in lane order
// [0,2,4,6, 1,3,5,7, 8,10,12,14, 9,11,13,15]. Inverse restores [p[2k][0..7], p[2k+1][0..7]].
ARCHZKP_TARGET_AVX512F inline void avx512_transpose_16x8_fwd(const __m512i v[8], __m512i out[8]) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(v[0], v[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(v[0], v[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(v[2], v[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(v[2], v[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(v[4], v[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(v[4], v[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(v[6], v[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(v[6], v[7]);

    const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
    const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
    const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
    const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
    const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

    out[0] = _mm512_shuffle_i32x4(u0, u4, 0x88);
    out[1] = _mm512_shuffle_i32x4(u1, u5, 0x88);
    out[2] = _mm512_shuffle_i32x4(u2, u6, 0x88);
    out[3] = _mm512_shuffle_i32x4(u3, u7, 0x88);
    out[4] = _mm512_shuffle_i32x4(u0, u4, 0xDD);
    out[5] = _mm512_shuffle_i32x4(u1, u5, 0xDD);
    out[6] = _mm512_shuffle_i32x4(u2, u6, 0xDD);
    out[7] = _mm512_shuffle_i32x4(u3, u7, 0xDD);
}

ARCHZKP_TARGET_AVX512F inline void avx512_transpose_16x8_inv(const __m512i cv[8], __m512i out[8]) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(cv[0], cv[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(cv[0], cv[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(cv[2], cv[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(cv[2], cv[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(cv[4], cv[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(cv[4], cv[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(cv[6], cv[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(cv[6], cv[7]);

    const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
    const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
    const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
    const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
    const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

    const __m512i idx_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    out[0] = _mm512_permutex2var_epi64(u0, idx_lo, u4);
    out[1] = _mm512_permutex2var_epi64(u1, idx_lo, u5);
    out[2] = _mm512_permutex2var_epi64(u2, idx_lo, u6);
    out[3] = _mm512_permutex2var_epi64(u3, idx_lo, u7);
    out[4] = _mm512_permutex2var_epi64(u0, idx_hi, u4);
    out[5] = _mm512_permutex2var_epi64(u1, idx_hi, u5);
    out[6] = _mm512_permutex2var_epi64(u2, idx_hi, u6);
    out[7] = _mm512_permutex2var_epi64(u3, idx_hi, u7);
}

ARCHZKP_TARGET_AVX512F inline void blake3_merkle_nodes_avx512_16x_core(const __m512i L[8],
                                                                       const __m512i R[8],
                                                                       Digest256* parents) noexcept {
    __m512i m[16];
    m[0] = _mm512_or_si512(_mm512_set1_epi32(0x01), _mm512_slli_epi32(L[0], 8));
    for (int w = 1; w < 8; ++w) {
        m[w] = _mm512_or_si512(_mm512_srli_epi32(L[w - 1], 24), _mm512_slli_epi32(L[w], 8));
    }
    m[8] = _mm512_or_si512(_mm512_srli_epi32(L[7], 24), _mm512_slli_epi32(R[0], 8));
    for (int w = 1; w < 8; ++w) {
        m[8 + w] = _mm512_or_si512(_mm512_srli_epi32(R[w - 1], 24), _mm512_slli_epi32(R[w], 8));
    }

    __m512i cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[i]));
    blake3_compress_avx512_16x(cv, m, 0ULL, 64U, BLAKE3_FLAG_CHUNK_START);

    const __m512i zero = _mm512_setzero_si512();
    __m512i m2[16];
    m2[0] = _mm512_srli_epi32(R[7], 24);
    for (int i = 1; i < 16; ++i) m2[i] = zero;
    blake3_compress_avx512_16x(cv, m2, 0ULL, 1U, BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);

    __m512i out_vecs[8];
    avx512_transpose_16x8_inv(cv, out_vecs);
    for (int k = 0; k < 8; ++k) {
        _mm512_storeu_si512(parents[2 * k].data(), out_vecs[k]);
    }
}

ARCHZKP_TARGET_AVX512F void blake3_merkle_nodes_avx512_16x(const Digest256* children, Digest256* parents) noexcept {
    __m512i raw_l[8], raw_r[8], L[8], R[8];
    for (int k = 0; k < 8; ++k) {
        const __m512i c0 = _mm512_loadu_si512(children[4 * k].data());      // [L_{2k}, R_{2k}]
        const __m512i c1 = _mm512_loadu_si512(children[4 * k + 2].data());  // [L_{2k+1}, R_{2k+1}]
        raw_l[k] = _mm512_shuffle_i64x2(c0, c1, 0x44);                      // [L_{2k}, L_{2k+1}]
        raw_r[k] = _mm512_shuffle_i64x2(c0, c1, 0xEE);                      // [R_{2k}, R_{2k+1}]
    }
    avx512_transpose_16x8_fwd(raw_l, L);
    avx512_transpose_16x8_fwd(raw_r, R);
    blake3_merkle_nodes_avx512_16x_core(L, R, parents);
}

ARCHZKP_TARGET_AVX512F void blake3_merkle_nodes_split_avx512_16x(const Digest256* left,
                                                                 const Digest256* right,
                                                                 Digest256* parents) noexcept {
    __m512i raw_l[8], raw_r[8], L[8], R[8];
    for (int k = 0; k < 8; ++k) {
        raw_l[k] = _mm512_loadu_si512(left[2 * k].data());
        raw_r[k] = _mm512_loadu_si512(right[2 * k].data());
    }
    avx512_transpose_16x8_fwd(raw_l, L);
    avx512_transpose_16x8_fwd(raw_r, R);
    blake3_merkle_nodes_avx512_16x_core(L, R, parents);
}

ARCHZKP_TARGET_AVX512F inline void load_v16_avx512(const uint64_t* row_major_codewords,
                                                   size_t n_cols,
                                                   size_t col_base,
                                                   bool has_salt,
                                                   const uint64_t s0[16],
                                                   const uint64_t s1[16],
                                                   size_t idx,
                                                   __m512i& lo_out,
                                                   __m512i& hi_out) noexcept {
    alignas(64) uint32_t lo_arr[16];
    alignas(64) uint32_t hi_arr[16];
    if (has_salt && idx < 2ULL) {
        const uint64_t* src = (idx == 0ULL) ? s0 : s1;
        for (int lane = 0; lane < 16; ++lane) {
            lo_arr[lane] = static_cast<uint32_t>(src[lane]);
            hi_arr[lane] = static_cast<uint32_t>(src[lane] >> 32);
        }
    } else {
        const size_t row = has_salt ? (idx - 2ULL) : idx;
        const uint64_t* row_ptr = row_major_codewords + row * n_cols + col_base;
        for (int lane = 0; lane < 16; ++lane) {
            const uint64_t x = row_ptr[lane];
            lo_arr[lane] = static_cast<uint32_t>(x);
            hi_arr[lane] = static_cast<uint32_t>(x >> 32);
        }
    }
    lo_out = _mm512_load_si512(lo_arr);
    hi_out = _mm512_load_si512(hi_arr);
}

ARCHZKP_TARGET_AVX512F void blake3_hash_salted_fp_columns_avx512_16x(const uint64_t* row_major_codewords,
                                                                     size_t m_rows,
                                                                     size_t n_cols,
                                                                     size_t col_base,
                                                                     const Salt128* salts_or_null,
                                                                     Digest256* leaves_out) noexcept {
    const bool has_salt = (salts_or_null != nullptr);
    const size_t total_u64 = m_rows + (has_salt ? 2ULL : 0ULL);
    const size_t num_full_blocks = total_u64 / 8ULL;
    const size_t rem_u64 = total_u64 % 8ULL;

    uint64_t s0[16] = {};
    uint64_t s1[16] = {};
    if (has_salt) {
        for (int lane = 0; lane < 16; ++lane) {
            s0[lane] = load_u64_le(salts_or_null[col_base + lane].data());
            s1[lane] = load_u64_le(salts_or_null[col_base + lane].data() + 8);
        }
    }

    __m512i iv[8];
    __m512i cv[8];
    for (int i = 0; i < 8; ++i) {
        iv[i] = _mm512_set1_epi32(static_cast<int>(BLAKE3_IV[i]));
        cv[i] = iv[i];
    }
    alignas(64) __m512i cv_stack[54][8];
    uint32_t cv_stack_len = 0U;
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    __m512i carry = _mm512_setzero_si512();

    for (size_t b = 0; b < num_full_blocks; ++b) {
        __m512i m[16];
        const size_t base = b * 8ULL;
        for (size_t k = 0; k < 8; ++k) {
            __m512i lo, hi;
            load_v16_avx512(row_major_codewords, n_cols, col_base, has_salt, s0, s1, base + k, lo, hi);
            m[2 * k] = _mm512_or_si512(carry, _mm512_slli_epi32(lo, 8));
            m[2 * k + 1] = _mm512_or_si512(_mm512_srli_epi32(lo, 24), _mm512_slli_epi32(hi, 8));
            carry = _mm512_srli_epi32(hi, 24);
        }
        uint32_t flags = (block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
        if (block_in_chunk == 15U) flags |= BLAKE3_FLAG_CHUNK_END;
        blake3_compress_avx512_16x(cv, m, chunk_counter, 64U, flags);

        if (block_in_chunk == 15U) {
            ++chunk_counter;
            uint64_t total_chunks = chunk_counter;
            while ((total_chunks & 1ULL) == 0ULL) {
                --cv_stack_len;
                __m512i pm[16];
                for (int i = 0; i < 8; ++i) {
                    pm[i] = cv_stack[cv_stack_len][i];
                    pm[i + 8] = cv[i];
                    cv[i] = iv[i];
                }
                blake3_compress_avx512_16x(cv, pm, 0ULL, 64U, BLAKE3_FLAG_PARENT);
                total_chunks >>= 1ULL;
            }
            for (int i = 0; i < 8; ++i) cv_stack[cv_stack_len][i] = cv[i];
            ++cv_stack_len;
            for (int i = 0; i < 8; ++i) cv[i] = iv[i];
            block_in_chunk = 0U;
        } else {
            ++block_in_chunk;
        }
    }

    const __m512i zero = _mm512_setzero_si512();
    __m512i m[16];
    for (int i = 0; i < 16; ++i) m[i] = zero;
    const size_t rem_base = num_full_blocks * 8ULL;
    for (size_t k = 0; k < rem_u64; ++k) {
        __m512i lo, hi;
        load_v16_avx512(row_major_codewords, n_cols, col_base, has_salt, s0, s1, rem_base + k, lo, hi);
        m[2 * k] = _mm512_or_si512(carry, _mm512_slli_epi32(lo, 8));
        m[2 * k + 1] = _mm512_or_si512(_mm512_srli_epi32(lo, 24), _mm512_slli_epi32(hi, 8));
        carry = _mm512_srli_epi32(hi, 24);
    }
    m[2 * rem_u64] = carry;

    const uint32_t last_flags =
        ((block_in_chunk == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) |
        BLAKE3_FLAG_CHUNK_END |
        ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
    blake3_compress_avx512_16x(cv, m, chunk_counter, static_cast<uint32_t>(1ULL + 8ULL * rem_u64), last_flags);

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        __m512i pm[16];
        for (int i = 0; i < 8; ++i) {
            pm[i] = cv_stack[cv_stack_len][i];
            pm[i + 8] = cv[i];
            cv[i] = iv[i];
        }
        const uint32_t pflags = BLAKE3_FLAG_PARENT | ((cv_stack_len == 0U) ? BLAKE3_FLAG_ROOT : 0U);
        blake3_compress_avx512_16x(cv, pm, 0ULL, 64U, pflags);
    }

    alignas(64) uint32_t out_words[8][16];
    for (int w = 0; w < 8; ++w) {
        _mm512_store_si512(out_words[w], cv[w]);
    }
    for (int lane = 0; lane < 16; ++lane) {
        for (int w = 0; w < 8; ++w) {
            store_u32_le(leaves_out[col_base + lane].data() + 4 * w, out_words[w][lane]);
        }
    }
}

ARCHZKP_TARGET_AVX512F void transcript_squeeze_limbs_avx512_16x(const uint32_t base_cv[8],
                                                                uint32_t blocks_compressed,
                                                                const uint8_t rem_buf[64],
                                                                size_t rem_len,
                                                                uint64_t k_base,
                                                                size_t n_valid,
                                                                Fp* limbs_out) noexcept {
    const uint32_t start_flag = (blocks_compressed == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
    __m512i cv_v[8];
    for (int i = 0; i < 8; ++i) {
        cv_v[i] = _mm512_set1_epi32(static_cast<int>(base_cv[i]));
    }
    const __m512i zero = _mm512_setzero_si512();
    __m512i out_v[16];

    if (rem_len <= 56) {
        alignas(64) uint32_t m_arr[16][16];
        for (int w = 0; w < 16; ++w) {
            const uint32_t sw = load_u32_le(rem_buf + 4 * w);
            for (int lane = 0; lane < 16; ++lane) m_arr[w][lane] = sw;
        }
        uint8_t tmp[64];
        for (size_t lane = 0; lane < n_valid; ++lane) {
            std::memcpy(tmp, rem_buf, 64);
            store_u64_le(tmp + rem_len, k_base + static_cast<uint64_t>(lane));
            const size_t w_lo = rem_len >> 2U;
            const size_t w_hi = (rem_len + 7U) >> 2U;
            for (size_t w = w_lo; w <= w_hi; ++w) {
                m_arr[w][lane] = load_u32_le(tmp + 4 * w);
            }
        }
        __m512i m[16];
        for (int w = 0; w < 16; ++w) m[w] = _mm512_load_si512(m_arr[w]);
        const __m512i blen = _mm512_set1_epi32(static_cast<int>(rem_len + 8));
        const __m512i flg = _mm512_set1_epi32(
            static_cast<int>(start_flag | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));
        blake3_compress_xof_avx512_16x(cv_v, m, zero, zero, blen, flg, out_v);
    } else {
        const size_t first_part = 64 - rem_len;
        const size_t second_part = 8 - first_part;
        alignas(64) uint32_t m0_arr[16][16];
        alignas(64) uint32_t m1_arr[16][16] = {};
        for (int w = 0; w < 16; ++w) {
            const uint32_t sw = load_u32_le(rem_buf + 4 * w);
            for (int lane = 0; lane < 16; ++lane) m0_arr[w][lane] = sw;
        }
        for (size_t lane = 0; lane < n_valid; ++lane) {
            uint8_t b0[64];
            uint8_t b1[64] = {};
            std::memcpy(b0, rem_buf, rem_len);
            uint8_t idx_le[8];
            store_u64_le(idx_le, k_base + static_cast<uint64_t>(lane));
            std::memcpy(b0 + rem_len, idx_le, first_part);
            std::memcpy(b1, idx_le + first_part, second_part);
            for (size_t w = (rem_len >> 2U); w < 16; ++w) m0_arr[w][lane] = load_u32_le(b0 + 4 * w);
            m1_arr[0][lane] = load_u32_le(b1);
            m1_arr[1][lane] = load_u32_le(b1 + 4);
        }
        __m512i m0[16], m1[16];
        for (int w = 0; w < 16; ++w) {
            m0[w] = _mm512_load_si512(m0_arr[w]);
            m1[w] = _mm512_load_si512(m1_arr[w]);
        }
        blake3_compress_avx512_16x(cv_v, m0, 0ULL, 64U, start_flag);
        const __m512i blen1 = _mm512_set1_epi32(static_cast<int>(second_part));
        const __m512i flg1 = _mm512_set1_epi32(static_cast<int>(BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT));
        blake3_compress_xof_avx512_16x(cv_v, m1, zero, zero, blen1, flg1, out_v);
    }

    alignas(64) uint32_t words[16][16];
    for (int w = 0; w < 16; ++w) {
        _mm512_store_si512(words[w], out_v[w]);
    }
    for (size_t lane = 0; lane < n_valid; ++lane) {
        uint32_t lw[16];
        for (int w = 0; w < 16; ++w) lw[w] = words[w][lane];
        limbs_out[lane] = reduce_512_u32_words_mod_p(lw);
    }
}
#endif  // ARCHZKP_HAS_AVX512_IMPL

inline int detect_cpu_simd_level() noexcept {
#if defined(__AVX512F__)
    return 2;
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const int level = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return level;
#elif defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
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

// Fast 1-block BLAKE3-256 of (0x03 || pow_seed[32] || u64_le(nonce)) returning big-endian top 32 bits.
inline uint32_t pow_eval_top32(const uint32_t seed_words[8], uint64_t nonce) noexcept {
    const uint32_t n_lo = static_cast<uint32_t>(nonce);
    const uint32_t n_hi = static_cast<uint32_t>(nonce >> 32);
    const uint32_t m[16] = {
        0x03U | (seed_words[0] << 8),
        (seed_words[0] >> 24) | (seed_words[1] << 8),
        (seed_words[1] >> 24) | (seed_words[2] << 8),
        (seed_words[2] >> 24) | (seed_words[3] << 8),
        (seed_words[3] >> 24) | (seed_words[4] << 8),
        (seed_words[4] >> 24) | (seed_words[5] << 8),
        (seed_words[5] >> 24) | (seed_words[6] << 8),
        (seed_words[6] >> 24) | (seed_words[7] << 8),
        (seed_words[7] >> 24) | (n_lo << 8),
        (n_lo >> 24) | (n_hi << 8),
        (n_hi >> 24),
        0U, 0U, 0U, 0U, 0U,
    };

    uint32_t cv[8] = {
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        BLAKE3_IV[4], BLAKE3_IV[5], BLAKE3_IV[6], BLAKE3_IV[7],
    };
    blake3_compress_in_place(cv, m, 0ULL, 41U,
                             BLAKE3_FLAG_CHUNK_START | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);

    const uint32_t out0 = cv[0];
    // Convert LE digest bytes [0..3] into big-endian uint32 for MSB leading-zero check (pow_bits <= 32).
    return ((out0 & 0x000000FFU) << 24) |
           ((out0 & 0x0000FF00U) << 8) |
           ((out0 & 0x00FF0000U) >> 8) |
           ((out0 & 0xFF000000U) >> 24);
}

inline bool check_top32_pow(uint32_t top32, uint32_t pow_bits) noexcept {
    if (pow_bits == 0U) return true;
    if (pow_bits >= 32U) return top32 == 0U;
    return (top32 >> (32U - pow_bits)) == 0U;
}

uint64_t cpu_grind_pow(const Digest256& pow_seed, uint32_t pow_bits) {
    if (pow_bits == 0U) {
        return 0ULL;
    }
    if (pow_bits > 32U) {
        throw std::invalid_argument("grind_pow: pow_bits must be <= 32");
    }

    uint32_t seed_words[8];
    for (int i = 0; i < 8; ++i) {
        seed_words[i] = load_u32_le(pow_seed.data() + 4 * i);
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
            const uint32_t top32 = pow_eval_top32(seed_words, nonce);
            if (check_top32_pow(top32, pow_bits)) {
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
        if (check_top32_pow(pow_eval_top32(seed_words, nonce), pow_bits)) {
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

// ============================================================================
// BLAKE3-256 Streaming State & One-Shot API
// ============================================================================

void Blake3State::init() noexcept {
    for (int i = 0; i < 8; ++i) {
        key_words_[i] = BLAKE3_IV[i];
        chunk_cv_[i] = BLAKE3_IV[i];
    }
    chunk_counter_ = 0ULL;
    chunk_buf_len_ = 0U;
    blocks_compressed_ = 0U;
    flags_ = 0U;
    cv_stack_len_ = 0U;
    initialized_ = true;
}

void Blake3State::init_keyed(std::span<const uint8_t> key) {
    if (key.size() != 32) {
        throw std::invalid_argument("Blake3State::init_keyed: key must be exactly 32 bytes");
    }
    for (int i = 0; i < 8; ++i) {
        key_words_[i] = load_u32_le(key.data() + 4 * i);
        chunk_cv_[i] = key_words_[i];
    }
    chunk_counter_ = 0ULL;
    chunk_buf_len_ = 0U;
    blocks_compressed_ = 0U;
    flags_ = BLAKE3_FLAG_KEYED_HASH;
    cv_stack_len_ = 0U;
    initialized_ = true;
}

void Blake3State::push_stack(const uint32_t cv[8]) noexcept {
    for (int i = 0; i < 8; ++i) {
        cv_stack_[cv_stack_len_][i] = cv[i];
    }
    ++cv_stack_len_;
}

void Blake3State::pop_stack(uint32_t out_cv[8]) noexcept {
    --cv_stack_len_;
    for (int i = 0; i < 8; ++i) {
        out_cv[i] = cv_stack_[cv_stack_len_][i];
    }
}

void Blake3State::add_chunk_chaining_value(uint32_t new_cv[8], uint64_t total_chunks) noexcept {
    while ((total_chunks & 1ULL) == 0ULL) {
        uint32_t left_cv[8];
        pop_stack(left_cv);
        uint32_t parent[8];
        blake3_parent_cv(left_cv, new_cv, key_words_, flags_, parent);
        for (int i = 0; i < 8; ++i) {
            new_cv[i] = parent[i];
        }
        total_chunks >>= 1ULL;
    }
    push_stack(new_cv);
}

void Blake3State::chunk_update(const uint8_t* input, size_t input_len) noexcept {
    while (input_len > 0) {
        if (chunk_buf_len_ == BLAKE3_BLOCK_LEN) {
            uint32_t m[16];
            for (int i = 0; i < 16; ++i) {
                m[i] = load_u32_le(chunk_buf_ + 4 * i);
            }
            const uint32_t start_flag = (blocks_compressed_ == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
            blake3_compress_in_place(chunk_cv_, m, chunk_counter_, 64U, flags_ | start_flag);
            ++blocks_compressed_;
            chunk_buf_len_ = 0U;
        }
        const size_t want = BLAKE3_BLOCK_LEN - chunk_buf_len_;
        const size_t take = (want < input_len) ? want : input_len;
        std::memcpy(chunk_buf_ + chunk_buf_len_, input, take);
        chunk_buf_len_ = static_cast<uint8_t>(chunk_buf_len_ + take);
        input += take;
        input_len -= take;
    }
}

void Blake3State::update(std::span<const uint8_t> data) noexcept {
    const uint8_t* input = data.data();
    size_t input_len = data.size();
    while (input_len > 0) {
        const size_t chunk_len = static_cast<size_t>(blocks_compressed_) * BLAKE3_BLOCK_LEN + chunk_buf_len_;
        if (chunk_len == BLAKE3_CHUNK_LEN) {
            uint32_t m[16];
            for (int i = 0; i < 16; ++i) {
                m[i] = load_u32_le(chunk_buf_ + 4 * i);
            }
            uint32_t chunk_cv[8];
            for (int i = 0; i < 8; ++i) {
                chunk_cv[i] = chunk_cv_[i];
            }
            const uint32_t start_flag = (blocks_compressed_ == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U;
            blake3_compress_in_place(chunk_cv, m, chunk_counter_, 64U,
                                     flags_ | start_flag | BLAKE3_FLAG_CHUNK_END);
            const uint64_t total_chunks = chunk_counter_ + 1ULL;
            add_chunk_chaining_value(chunk_cv, total_chunks);
            for (int i = 0; i < 8; ++i) {
                chunk_cv_[i] = key_words_[i];
            }
            chunk_counter_ = total_chunks;
            chunk_buf_len_ = 0U;
            blocks_compressed_ = 0U;
        }
        const size_t cur_chunk_len = static_cast<size_t>(blocks_compressed_) * BLAKE3_BLOCK_LEN + chunk_buf_len_;
        const size_t want = BLAKE3_CHUNK_LEN - cur_chunk_len;
        const size_t take = (want < input_len) ? want : input_len;
        chunk_update(input, take);
        input += take;
        input_len -= take;
    }
}

void Blake3State::update_u8(uint8_t v) noexcept {
    update(std::span<const uint8_t>(&v, 1));
}

void Blake3State::update_u32_le(uint32_t v) noexcept {
    uint8_t tmp[4];
    store_u32_le(tmp, v);
    update(tmp);
}

void Blake3State::update_u64_le(uint64_t v) noexcept {
    uint8_t tmp[8];
    store_u64_le(tmp, v);
    update(tmp);
}

void Blake3State::finalize(std::span<uint8_t> out) const {
    if (!initialized_) {
        throw std::logic_error("Blake3State::finalize called before init()");
    }
    if (out.empty()) {
        return;
    }

    uint8_t padded[64] = {};
    if (chunk_buf_len_ > 0U) {
        std::memcpy(padded, chunk_buf_, chunk_buf_len_);
    }
    uint32_t out_cv[8];
    for (int i = 0; i < 8; ++i) {
        out_cv[i] = chunk_cv_[i];
    }
    uint32_t out_m[16];
    for (int i = 0; i < 16; ++i) {
        out_m[i] = load_u32_le(padded + 4 * i);
    }
    uint64_t out_counter = chunk_counter_;
    uint32_t out_block_len = static_cast<uint32_t>(chunk_buf_len_);
    uint32_t out_flags = flags_ | ((blocks_compressed_ == 0U) ? BLAKE3_FLAG_CHUNK_START : 0U) | BLAKE3_FLAG_CHUNK_END;

    size_t stack_idx = cv_stack_len_;
    while (stack_idx > 0) {
        --stack_idx;
        uint32_t right_cv[8];
        for (int i = 0; i < 8; ++i) right_cv[i] = out_cv[i];
        blake3_compress_in_place(right_cv, out_m, out_counter, out_block_len, out_flags);

        for (int i = 0; i < 8; ++i) {
            out_cv[i] = key_words_[i];
            out_m[i] = cv_stack_[stack_idx][i];
            out_m[i + 8] = right_cv[i];
        }
        out_counter = 0ULL;
        out_block_len = 64U;
        out_flags = flags_ | BLAKE3_FLAG_PARENT;
    }

    uint8_t* dst = out.data();
    size_t rem = out.size();
    uint64_t output_block_counter = 0ULL;
    while (rem > 0) {
        uint32_t words[16];
        blake3_compress_xof(out_cv, out_m, output_block_counter, out_block_len, out_flags | BLAKE3_FLAG_ROOT, words);
        uint8_t block_bytes[64];
        for (int i = 0; i < 16; ++i) {
            store_u32_le(block_bytes + 4 * i, words[i]);
        }
        const size_t take = (rem < 64) ? rem : 64;
        std::memcpy(dst, block_bytes, take);
        dst += take;
        rem -= take;
        ++output_block_counter;
    }
}

Digest256 Blake3State::finalize_256() const {
    Digest256 out{};
    finalize(out);
    return out;
}

Digest512 Blake3State::finalize_512() const {
    Digest512 out{};
    finalize(out);
    return out;
}

Digest256 blake3_256(std::span<const uint8_t> data) {
    Blake3State st;
    st.init();
    st.update(data);
    return st.finalize_256();
}

Digest256 blake3_256_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data) {
    Blake3State st;
    st.init_keyed(key);
    st.update(data);
    return st.finalize_256();
}

Digest512 blake3_xof_512(std::span<const uint8_t> data) {
    Blake3State st;
    st.init();
    st.update(data);
    return st.finalize_512();
}

Digest512 blake3_xof_512_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data) {
    Blake3State st;
    st.init_keyed(key);
    st.update(data);
    return st.finalize_512();
}

Digest256 blake3_merkle_leaf(std::span<const uint8_t> payload) {
    Blake3State st;
    st.init();
    st.update_u8(0x00);
    st.update(payload);
    return st.finalize_256();
}

Digest256 blake3_merkle_node(const Digest256& left, const Digest256& right) {
    // Unrolled 2-block single-chunk BLAKE3-256 of (0x01 || left[0..31] || right[0..31]) directly in registers.
    const uint32_t l0 = load_u32_le(left.data() + 0);
    const uint32_t l1 = load_u32_le(left.data() + 4);
    const uint32_t l2 = load_u32_le(left.data() + 8);
    const uint32_t l3 = load_u32_le(left.data() + 12);
    const uint32_t l4 = load_u32_le(left.data() + 16);
    const uint32_t l5 = load_u32_le(left.data() + 20);
    const uint32_t l6 = load_u32_le(left.data() + 24);
    const uint32_t l7 = load_u32_le(left.data() + 28);

    const uint32_t r0 = load_u32_le(right.data() + 0);
    const uint32_t r1 = load_u32_le(right.data() + 4);
    const uint32_t r2 = load_u32_le(right.data() + 8);
    const uint32_t r3 = load_u32_le(right.data() + 12);
    const uint32_t r4 = load_u32_le(right.data() + 16);
    const uint32_t r5 = load_u32_le(right.data() + 20);
    const uint32_t r6 = load_u32_le(right.data() + 24);
    const uint32_t r7 = load_u32_le(right.data() + 28);

    const uint32_t m0[16] = {
        0x01U | (l0 << 8),
        (l0 >> 24) | (l1 << 8),
        (l1 >> 24) | (l2 << 8),
        (l2 >> 24) | (l3 << 8),
        (l3 >> 24) | (l4 << 8),
        (l4 >> 24) | (l5 << 8),
        (l5 >> 24) | (l6 << 8),
        (l6 >> 24) | (l7 << 8),
        (l7 >> 24) | (r0 << 8),
        (r0 >> 24) | (r1 << 8),
        (r1 >> 24) | (r2 << 8),
        (r2 >> 24) | (r3 << 8),
        (r3 >> 24) | (r4 << 8),
        (r4 >> 24) | (r5 << 8),
        (r5 >> 24) | (r6 << 8),
        (r6 >> 24) | (r7 << 8),
    };

    uint32_t cv[8] = {
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        BLAKE3_IV[4], BLAKE3_IV[5], BLAKE3_IV[6], BLAKE3_IV[7],
    };
    blake3_compress_in_place(cv, m0, 0ULL, 64U, BLAKE3_FLAG_CHUNK_START);

    const uint32_t m1[16] = {
        (r7 >> 24), 0U, 0U, 0U, 0U, 0U, 0U, 0U,
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    blake3_compress_in_place(cv, m1, 0ULL, 1U, BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);

    Digest256 out{};
    for (int i = 0; i < 8; ++i) {
        store_u32_le(out.data() + 4 * i, cv[i]);
    }
    return out;
}

Digest256 blake2b_merkle_leaf(std::span<const uint8_t> payload) {
    return blake3_merkle_leaf(payload);
}

Digest256 blake2b_merkle_node(const Digest256& left, const Digest256& right) {
    return blake3_merkle_node(left, right);
}

void blake3_merkle_nodes_batch(const Digest256* left,
                               const Digest256* right,
                               Digest256* out,
                               size_t count) noexcept {
    if (count == 0 || left == nullptr || right == nullptr || out == nullptr) {
        return;
    }
    const int simd = detect_cpu_simd_level();
    size_t i = 0;
#if defined(ARCHZKP_HAS_AVX512_IMPL)
    if (simd >= 2 && count >= 16) {
        const size_t groups = count / 16;
        if (count >= 1024) {
#if defined(_OPENMP)
            const int nt = std::min<int>(omp_get_max_threads(), 8);
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t g = 0; g < groups; ++g) {
                blake3_merkle_nodes_split_avx512_16x(left + 16 * g, right + 16 * g, out + 16 * g);
            }
        } else {
            for (size_t g = 0; g < groups; ++g) {
                blake3_merkle_nodes_split_avx512_16x(left + 16 * g, right + 16 * g, out + 16 * g);
            }
        }
        i = groups * 16;
    }
#endif
#if defined(ARCHZKP_HAS_AVX2_IMPL)
    if (simd >= 1 && (count - i) >= 8) {
        const size_t groups = (count - i) / 8;
        if (i == 0 && count >= 1024) {
#if defined(_OPENMP)
            const int nt = std::min<int>(omp_get_max_threads(), 8);
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t g = 0; g < groups; ++g) {
                blake3_merkle_nodes_split_avx2_8x(left + 8 * g, right + 8 * g, out + 8 * g);
            }
        } else {
            for (size_t g = 0; g < groups; ++g) {
                blake3_merkle_nodes_split_avx2_8x(left + i + 8 * g, right + i + 8 * g, out + i + 8 * g);
            }
        }
        i += groups * 8;
    }
#endif
    (void)simd;
    for (; i < count; ++i) {
        out[i] = blake3_merkle_node(left[i], right[i]);
    }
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

    const int simd = detect_cpu_simd_level();
    for (size_t level = n >> 1; level >= 1; level >>= 1) {
        Digest256* parents = tree_nodes_out.data() + level;
        const Digest256* children = tree_nodes_out.data() + 2 * level;

#if defined(ARCHZKP_HAS_AVX512_IMPL)
        if (simd >= 2 && level >= 16) {
            const size_t blocks = level / 16;
            if (level >= 256) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (size_t b = 0; b < blocks; ++b) {
                    blake3_merkle_nodes_avx512_16x(children + 32 * b, parents + 16 * b);
                }
            } else {
                for (size_t b = 0; b < blocks; ++b) {
                    blake3_merkle_nodes_avx512_16x(children + 32 * b, parents + 16 * b);
                }
            }
            if (level == 1) break;
            continue;
        }
#endif
#if defined(ARCHZKP_HAS_AVX2_IMPL)
        if (simd >= 1 && level >= 8) {
            const size_t blocks = level / 8;
            if (level >= 256) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (size_t b = 0; b < blocks; ++b) {
                    blake3_merkle_nodes_avx2_8x(children + 16 * b, parents + 8 * b);
                }
            } else {
                for (size_t b = 0; b < blocks; ++b) {
                    blake3_merkle_nodes_avx2_8x(children + 16 * b, parents + 8 * b);
                }
            }
            if (level == 1) break;
            continue;
        }
#endif
        (void)simd;
        if (level >= 256) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t i = 0; i < level; ++i) {
                parents[i] = blake3_merkle_node(children[2 * i], children[2 * i + 1]);
            }
        } else {
            for (size_t i = 0; i < level; ++i) {
                parents[i] = blake3_merkle_node(children[2 * i], children[2 * i + 1]);
            }
        }
        if (level == 1) {
            break;
        }
    }
}

void blake3_hash_salted_fp_columns_cpu(const uint64_t* row_major_codewords,
                                       size_t m_rows,
                                       size_t n_cols,
                                       const Salt128* salts_or_null,
                                       Digest256* leaves_out) {
    if (n_cols == 0) {
        return;
    }
    if (m_rows > 0 && row_major_codewords == nullptr) {
        throw std::invalid_argument("blake3_hash_salted_fp_columns_cpu: null codewords pointer");
    }
    if (leaves_out == nullptr) {
        throw std::invalid_argument("blake3_hash_salted_fp_columns_cpu: null leaves_out pointer");
    }

    const int simd = detect_cpu_simd_level();
#if defined(ARCHZKP_HAS_AVX512_IMPL)
    if (simd >= 2 && n_cols >= 16) {
        const size_t full_groups = n_cols / 16;
        if (n_cols >= 64) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t g = 0; g < full_groups; ++g) {
                blake3_hash_salted_fp_columns_avx512_16x(
                    row_major_codewords, m_rows, n_cols, g * 16, salts_or_null, leaves_out);
            }
        } else {
            for (size_t g = 0; g < full_groups; ++g) {
                blake3_hash_salted_fp_columns_avx512_16x(
                    row_major_codewords, m_rows, n_cols, g * 16, salts_or_null, leaves_out);
            }
        }
        for (size_t col = full_groups * 16; col < n_cols; ++col) {
            blake3_hash_salted_fp_column_scalar(
                row_major_codewords, m_rows, n_cols, col,
                (salts_or_null != nullptr) ? &salts_or_null[col] : nullptr,
                leaves_out[col]);
        }
        return;
    }
#endif
#if defined(ARCHZKP_HAS_AVX2_IMPL)
    if (simd >= 1 && n_cols >= 8) {
        const size_t full_groups = n_cols / 8;
        if (n_cols >= 64) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (size_t g = 0; g < full_groups; ++g) {
                blake3_hash_salted_fp_columns_avx2_8x(
                    row_major_codewords, m_rows, n_cols, g * 8, salts_or_null, leaves_out);
            }
        } else {
            for (size_t g = 0; g < full_groups; ++g) {
                blake3_hash_salted_fp_columns_avx2_8x(
                    row_major_codewords, m_rows, n_cols, g * 8, salts_or_null, leaves_out);
            }
        }
        for (size_t col = full_groups * 8; col < n_cols; ++col) {
            blake3_hash_salted_fp_column_scalar(
                row_major_codewords, m_rows, n_cols, col,
                (salts_or_null != nullptr) ? &salts_or_null[col] : nullptr,
                leaves_out[col]);
        }
        return;
    }
#endif
    (void)simd;
    if (n_cols >= 64) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (size_t col = 0; col < n_cols; ++col) {
            blake3_hash_salted_fp_column_scalar(
                row_major_codewords, m_rows, n_cols, col,
                (salts_or_null != nullptr) ? &salts_or_null[col] : nullptr,
                leaves_out[col]);
        }
    } else {
        for (size_t col = 0; col < n_cols; ++col) {
            blake3_hash_salted_fp_column_scalar(
                row_major_codewords, m_rows, n_cols, col,
                (salts_or_null != nullptr) ? &salts_or_null[col] : nullptr,
                leaves_out[col]);
        }
    }
}

void blake3_hash_salted_fp_columns(std::span<const Fp> row_major_codewords,
                                   size_t m_rows,
                                   size_t n_cols,
                                   std::span<const Salt128> salts_or_empty,
                                   std::vector<Digest256>& leaves_out,
                                   bool prefer_cuda) {
    if (m_rows > 0 && n_cols > (SIZE_MAX / m_rows)) {
        throw std::invalid_argument("blake3_hash_salted_fp_columns: m_rows * n_cols overflow");
    }
    if (row_major_codewords.size() != m_rows * n_cols) {
        throw std::invalid_argument("blake3_hash_salted_fp_columns: codewords size mismatch");
    }
    if (!salts_or_empty.empty() && salts_or_empty.size() != n_cols) {
        throw std::invalid_argument("blake3_hash_salted_fp_columns: salts size mismatch");
    }
    if (n_cols == 0) {
        leaves_out.clear();
        return;
    }
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && m_rows <= 131069 && is_cuda_available()) {
        cuda::cuda_blake3_hash_salted_fp_columns_host(
            row_major_codewords, m_rows, n_cols, salts_or_empty, leaves_out);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    static_assert(sizeof(Fp) == sizeof(uint64_t), "Fp must be 8 bytes");
    leaves_out.resize(n_cols);
    const uint64_t* raw_ptr = row_major_codewords.empty()
                                  ? nullptr
                                  : reinterpret_cast<const uint64_t*>(row_major_codewords.data());
    const Salt128* salts_ptr = salts_or_empty.empty() ? nullptr : salts_or_empty.data();
    blake3_hash_salted_fp_columns_cpu(raw_ptr, m_rows, n_cols, salts_ptr, leaves_out.data());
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
// PrfDeriver (Keyed BLAKE3-256 / BLAKE3-XOF-512)
// ============================================================================

Salt128 PrfDeriver::derive_column_salt(uint32_t tree_id, uint64_t col_idx) const {
    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) {
        cv[i] = load_u32_le(seed_.data() + 4 * i);
    }
    // 24-byte message: "AZKP_PRF_SL2" || u32_le(tree_id) || u64_le(col_idx)
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x324C535FU,  // "_SL2"
        tree_id,
        static_cast<uint32_t>(col_idx),
        static_cast<uint32_t>(col_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    blake3_compress_in_place(cv, m, 0ULL, 24U,
                             BLAKE3_FLAG_KEYED_HASH | BLAKE3_FLAG_CHUNK_START |
                             BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT);
    Salt128 out{};
    for (int i = 0; i < 4; ++i) {
        store_u32_le(out.data() + 4 * i, cv[i]);
    }
    return out;
}

Fp PrfDeriver::derive_fp_blinder(uint32_t table_id, uint64_t row_idx, uint64_t blinder_idx) const {
    uint32_t key_words[8];
    for (int i = 0; i < 8; ++i) {
        key_words[i] = load_u32_le(seed_.data() + 4 * i);
    }
    // 32-byte message: "AZKP_PRF_FP2" || u32_le(table_id) || u64_le(row_idx) || u64_le(blinder_idx)
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3250465FU,  // "_FP2"
        table_id,
        static_cast<uint32_t>(row_idx),
        static_cast<uint32_t>(row_idx >> 32),
        static_cast<uint32_t>(blinder_idx),
        static_cast<uint32_t>(blinder_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t words[16];
    blake3_compress_xof(key_words, m, 0ULL, 32U,
                        BLAKE3_FLAG_KEYED_HASH | BLAKE3_FLAG_CHUNK_START |
                        BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT,
                        words);
    return reduce_512_u32_words_mod_p(words);
}

ExtField PrfDeriver::derive_ext_blinder(uint32_t stream_id, uint64_t idx) const {
    uint32_t key_words[8];
    for (int i = 0; i < 8; ++i) {
        key_words[i] = load_u32_le(seed_.data() + 4 * i);
    }
    // 24-byte message: "AZKP_PRF_EX2" || u32_le(stream_id) || u64_le(idx) -> 192B keyed BLAKE3-XOF
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3258455FU,  // "_EX2"
        stream_id,
        static_cast<uint32_t>(idx),
        static_cast<uint32_t>(idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    constexpr uint32_t kKeyedRoot =
        BLAKE3_FLAG_KEYED_HASH | BLAKE3_FLAG_CHUNK_START | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT;
    Fp limbs[3];
    for (uint64_t ctr = 0; ctr < 3ULL; ++ctr) {
        uint32_t words[16];
        blake3_compress_xof(key_words, m, ctr, 24U, kKeyedRoot, words);
        limbs[ctr] = reduce_512_u32_words_mod_p(words);
    }
    return ExtField(limbs[0], limbs[1], limbs[2]);
}

void PrfDeriver::fill_fp_blinders(uint32_t table_id, uint64_t row_idx, std::span<Fp> out) const {
    const size_t n = out.size();
    uint32_t key_words[8];
    for (int i = 0; i < 8; ++i) {
        key_words[i] = load_u32_le(seed_.data() + 4 * i);
    }
    constexpr uint32_t kKeyedRoot =
        BLAKE3_FLAG_KEYED_HASH | BLAKE3_FLAG_CHUNK_START | BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT;
    const uint32_t r_lo = static_cast<uint32_t>(row_idx);
    const uint32_t r_hi = static_cast<uint32_t>(row_idx >> 32);

    auto eval_one = [&](uint64_t blinder_idx) noexcept -> Fp {
        const uint32_t m[16] = {
            0x504B5A41U, 0x4652505FU, 0x3250465FU, table_id,
            r_lo, r_hi,
            static_cast<uint32_t>(blinder_idx),
            static_cast<uint32_t>(blinder_idx >> 32),
            0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
        };
        uint32_t words[16];
        blake3_compress_xof(key_words, m, 0ULL, 32U, kKeyedRoot, words);
        return reduce_512_u32_words_mod_p(words);
    };

    if (n >= 1024) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < n; ++i) {
            out[i] = eval_one(static_cast<uint64_t>(i));
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            out[i] = eval_one(static_cast<uint64_t>(i));
        }
    }
}

// ============================================================================
// Transcript (BLAKE3-256 / BLAKE3-XOF-512)
// ============================================================================

Transcript::Transcript(std::string_view domain_tag) {
    static constexpr const char kInitTag[16] = "AZKP_FS_INIT_V2";
    const size_t total = 1 + 15 + 8 + domain_tag.size();
    if (total <= 256) {
        uint8_t buf[256];
        buf[0] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(buf + 1, kInitTag, 15);
        store_u64_le(buf + 16, static_cast<uint64_t>(domain_tag.size()));
        if (!domain_tag.empty()) {
            std::memcpy(buf + 24, domain_tag.data(), domain_tag.size());
        }
        state_ = blake3_256_single_chunk(buf, total);
        return;
    }
    Blake3State st;
    st.init();
    st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kInitTag), 15));
    st.update_u64_le(static_cast<uint64_t>(domain_tag.size()));
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(domain_tag.data()), domain_tag.size()));
    state_ = st.finalize_256();
}

void Transcript::absorb_tagged(uint8_t op_tag, std::string_view label, std::span<const uint8_t> payload) {
    // Fast-path stack buffer (<= 256 B, single BLAKE3 chunk) eliminates 1,728 B Blake3State & 7 update() calls.
    if (label.size() <= 128 && payload.size() <= 78) {
        uint8_t buf[256];
        size_t pos = 0;
        buf[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(buf + pos, state_.data(), 32);
        pos += 32;
        buf[pos++] = op_tag;
        store_u64_le(buf + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(buf + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u64_le(buf + pos, static_cast<uint64_t>(payload.size()));
        pos += 8;
        if (!payload.empty()) {
            std::memcpy(buf + pos, payload.data(), payload.size());
            pos += payload.size();
        }
        state_ = blake3_256_single_chunk(buf, pos);
        return;
    }
    Blake3State st;
    st.init();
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
    if (label.size() <= 126 && values.size() <= 10) {
        uint8_t buf[256];
        size_t pos = 0;
        buf[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(buf + pos, state_.data(), 32);
        pos += 32;
        buf[pos++] = OP_ABSORB_FP_VEC;
        store_u64_le(buf + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(buf + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u64_le(buf + pos, static_cast<uint64_t>(values.size()));
        pos += 8;
        const size_t n = values.size();
        for (size_t i = 0; i < n; ++i) {
            store_u64_le(buf + pos, values[i].v);
            pos += 8;
        }
        state_ = blake3_256_single_chunk(buf, pos);
        return;
    }
    Blake3State st;
    st.init();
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
    if (label.size() <= 62 && values.size() <= 6) {
        uint8_t buf[256];
        size_t pos = 0;
        buf[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(buf + pos, state_.data(), 32);
        pos += 32;
        buf[pos++] = OP_ABSORB_EXT_VEC;
        store_u64_le(buf + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(buf + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u64_le(buf + pos, static_cast<uint64_t>(values.size()));
        pos += 8;
        const size_t n = values.size();
        for (size_t i = 0; i < n; ++i) {
            store_u64_le(buf + pos, values[i].c0.v);
            store_u64_le(buf + pos + 8, values[i].c1.v);
            store_u64_le(buf + pos + 16, values[i].c2.v);
            pos += 24;
        }
        state_ = blake3_256_single_chunk(buf, pos);
        return;
    }
    Blake3State st;
    st.init();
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
    if (label.size() <= 974) {
        uint8_t prefix[1024];
        size_t pos = 0;
        prefix[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(prefix + pos, state_.data(), 32);
        pos += 32;
        prefix[pos++] = OP_SQUEEZE_FP;
        store_u64_le(prefix + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(prefix + pos, label.data(), label.size());
            pos += label.size();
        }
        uint32_t base_cv[8];
        uint32_t blocks_compressed = 0U;
        uint8_t rem_buf[64];
        size_t rem_len = 0;
        transcript_compress_shared_prefix(prefix, pos, base_cv, blocks_compressed, rem_buf, rem_len);
        const Fp val = transcript_finalize_xof_u64_scalar(base_cv, blocks_compressed, rem_buf, rem_len, 0ULL);
        state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
        return val;
    }

    Blake3State out_st;
    out_st.init();
    out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    out_st.update(state_);
    out_st.update_u8(OP_SQUEEZE_FP);
    out_st.update_u64_le(static_cast<uint64_t>(label.size()));
    out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    out_st.update_u64_le(0ULL);
    const Digest512 raw = out_st.finalize_512();

    Blake3State nxt;
    nxt.init();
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
    if (label.size() <= 974) {
        uint8_t prefix[1024];
        size_t pos = 0;
        prefix[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(prefix + pos, state_.data(), 32);
        pos += 32;
        prefix[pos++] = OP_SQUEEZE_EXT;
        store_u64_le(prefix + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(prefix + pos, label.data(), label.size());
            pos += label.size();
        }
        uint32_t base_cv[8];
        uint32_t blocks_compressed = 0U;
        uint8_t rem_buf[64];
        size_t rem_len = 0;
        transcript_compress_shared_prefix(prefix, pos, base_cv, blocks_compressed, rem_buf, rem_len);

        Fp limbs[3];
#if defined(ARCHZKP_HAS_AVX2_IMPL)
        if (detect_cpu_simd_level() >= 1) {
            transcript_squeeze_ext_avx2_4x(base_cv, blocks_compressed, rem_buf, rem_len, limbs, state_);
            return ExtField(limbs[0], limbs[1], limbs[2]);
        }
#endif
        for (uint64_t i = 0; i < 3ULL; ++i) {
            limbs[i] = transcript_finalize_xof_u64_scalar(base_cv, blocks_compressed, rem_buf, rem_len, i);
        }
        state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
        return ExtField(limbs[0], limbs[1], limbs[2]);
    }

    Fp limbs[3];
    for (uint64_t i = 0; i < 3; ++i) {
        Blake3State out_st;
        out_st.init();
        out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
        out_st.update(state_);
        out_st.update_u8(OP_SQUEEZE_EXT);
        out_st.update_u64_le(static_cast<uint64_t>(label.size()));
        out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
        out_st.update_u64_le(i);
        limbs[i] = reduce_512_mod_p(out_st.finalize_512());
    }

    Blake3State nxt;
    nxt.init();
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
    if (label.size() <= 966) {
        uint8_t prefix[1024];
        size_t pos = 0;
        prefix[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(prefix + pos, state_.data(), 32);
        pos += 32;
        prefix[pos++] = OP_SQUEEZE_EXT_VEC;
        store_u64_le(prefix + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(prefix + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u64_le(prefix + pos, static_cast<uint64_t>(count));
        pos += 8;

        uint32_t base_cv[8];
        uint32_t blocks_compressed = 0U;
        uint8_t rem_buf[64];
        size_t rem_len = 0;
        transcript_compress_shared_prefix(prefix, pos, base_cv, blocks_compressed, rem_buf, rem_len);

        const size_t total_limbs = count * 3;
        if (total_limbs > 0) {
            std::vector<Fp> flat(total_limbs);
            const int simd = detect_cpu_simd_level();
            size_t k = 0;
#if defined(ARCHZKP_HAS_AVX512_IMPL)
            if (simd >= 2 && total_limbs >= 12) {
                while (k < total_limbs) {
                    const size_t batch = std::min<size_t>(16, total_limbs - k);
                    if (batch < 6) break;
                    transcript_squeeze_limbs_avx512_16x(
                        base_cv, blocks_compressed, rem_buf, rem_len, static_cast<uint64_t>(k), batch, flat.data() + k);
                    k += batch;
                }
            }
#endif
#if defined(ARCHZKP_HAS_AVX2_IMPL)
            if (simd >= 1 && (total_limbs - k) >= 4) {
                while (k < total_limbs) {
                    const size_t batch = std::min<size_t>(8, total_limbs - k);
                    if (batch < 3) break;
                    transcript_squeeze_limbs_avx2_8x(
                        base_cv, blocks_compressed, rem_buf, rem_len, static_cast<uint64_t>(k), batch, flat.data() + k);
                    k += batch;
                }
            }
#endif
            (void)simd;
            for (; k < total_limbs; ++k) {
                flat[k] = transcript_finalize_xof_u64_scalar(
                    base_cv, blocks_compressed, rem_buf, rem_len, static_cast<uint64_t>(k));
            }
            for (size_t i = 0; i < count; ++i) {
                out[i] = ExtField(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]);
            }
        }
        state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
        return out;
    }

    for (size_t i = 0; i < count; ++i) {
        Fp limbs[3];
        for (uint64_t limb = 0; limb < 3; ++limb) {
            Blake3State out_st;
            out_st.init();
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

    Blake3State nxt;
    nxt.init();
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
    if (label.size() <= 974) {
        uint8_t prefix[1024];
        size_t pos = 0;
        prefix[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(prefix + pos, state_.data(), 32);
        pos += 32;
        prefix[pos++] = OP_SQUEEZE_U64;
        store_u64_le(prefix + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(prefix + pos, label.data(), label.size());
            pos += label.size();
        }
        uint32_t base_cv[8];
        uint32_t blocks_compressed = 0U;
        uint8_t rem_buf[64];
        size_t rem_len = 0;
        transcript_compress_shared_prefix(prefix, pos, base_cv, blocks_compressed, rem_buf, rem_len);
        const Digest256 raw = transcript_finalize_256_u64_scalar(base_cv, blocks_compressed, rem_buf, rem_len, 0ULL);
        state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
        return load_u64_le(raw.data());
    }

    Blake3State out_st;
    out_st.init();
    out_st.update_u8(DOMAIN_TAG_TRANSCRIPT);
    out_st.update(state_);
    out_st.update_u8(OP_SQUEEZE_U64);
    out_st.update_u64_le(static_cast<uint64_t>(label.size()));
    out_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    out_st.update_u64_le(0ULL);
    const Digest256 raw = out_st.finalize_256();

    Blake3State nxt;
    nxt.init();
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
    const bool use_fast = (label.size() <= 962);
    uint32_t base_cv[8];
    uint32_t blocks_compressed = 0U;
    uint8_t rem_buf[64];
    size_t rem_len = 0;
    if (use_fast) {
        uint8_t prefix[1024];
        size_t pos = 0;
        prefix[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(prefix + pos, state_.data(), 32);
        pos += 32;
        prefix[pos++] = OP_SQUEEZE_INDICES;
        store_u64_le(prefix + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(prefix + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u64_le(prefix + pos, n_code);
        pos += 8;
        store_u32_le(prefix + pos, q);
        pos += 4;
        transcript_compress_shared_prefix(prefix, pos, base_cv, blocks_compressed, rem_buf, rem_len);
    }

    if (q == 0) {
        if (use_fast) {
            state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
            return {};
        }
        // Still ratchet state deterministically
        Blake3State nxt;
        nxt.init();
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
        Digest256 block;
        if (use_fast) {
            block = transcript_finalize_256_u64_scalar(base_cv, blocks_compressed, rem_buf, rem_len, ctr++);
        } else {
            Blake3State st;
            st.init();
            st.update_u8(DOMAIN_TAG_TRANSCRIPT);
            st.update(state_);
            st.update_u8(OP_SQUEEZE_INDICES);
            st.update_u64_le(static_cast<uint64_t>(label.size()));
            st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
            st.update_u64_le(n_code);
            st.update_u32_le(q);
            st.update_u64_le(ctr++);
            block = st.finalize_256();
        }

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
    if (use_fast) {
        state_ = transcript_finalize_256_suffix_1(base_cv, blocks_compressed, rem_buf, rem_len, 0xFFU);
    } else {
        Blake3State nxt;
        nxt.init();
        nxt.update_u8(DOMAIN_TAG_TRANSCRIPT);
        nxt.update(state_);
        nxt.update_u8(OP_SQUEEZE_INDICES);
        nxt.update_u64_le(static_cast<uint64_t>(label.size()));
        nxt.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
        nxt.update_u64_le(n_code);
        nxt.update_u32_le(q);
        nxt.update_u8(0xFF);
        state_ = nxt.finalize_256();
    }

    return result;
}

Digest256 Transcript::derive_pow_seed(std::string_view label, uint32_t pow_bits) const {
    if (label.size() <= 210) {
        uint8_t buf[256];
        size_t pos = 0;
        buf[pos++] = DOMAIN_TAG_TRANSCRIPT;
        std::memcpy(buf + pos, state_.data(), 32);
        pos += 32;
        buf[pos++] = OP_POW_SEED;
        store_u64_le(buf + pos, static_cast<uint64_t>(label.size()));
        pos += 8;
        if (!label.empty()) {
            std::memcpy(buf + pos, label.data(), label.size());
            pos += label.size();
        }
        store_u32_le(buf + pos, pow_bits);
        pos += 4;
        return blake3_256_single_chunk(buf, pos);
    }
    Blake3State st;
    st.init();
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
    const Digest256 digest = blake3_256_single_chunk(msg, sizeof(msg));
    const bool ok = (count_leading_zero_bits(digest) >= pow_bits);
    if (ok) {
        absorb_pow_nonce(label, pow_bits, nonce);
    }
    return ok;
}

}  // namespace archzkp
