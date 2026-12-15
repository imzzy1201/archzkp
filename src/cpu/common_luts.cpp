#include "archzkp/common/luts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__SHA__) && defined(__SSSE3__)
#define ARCHZKP_USE_SHANI 1
#if defined(__AVX__)
#define ARCHZKP_SHANI_HAD_AVX 1
#endif
#if defined(__GNUC__) && !defined(__clang__) && defined(ARCHZKP_SHANI_HAD_AVX)
// Keep the SHA-NI compression core in pure legacy non-VEX SSE so modern Intel cores
// (Golden/Redwood Cove, Sapphire/Emerald Rapids) never incur 15x-20x VEX/SSE mixing stalls.
#pragma GCC push_options
#pragma GCC target("no-avx")
#define ARCHZKP_POP_NO_AVX 1
#endif
#include <immintrin.h>
#endif

namespace archzkp {
namespace {

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

#if defined(ARCHZKP_USE_SHANI)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void sha256_compress_blocks_shani(uint32_t state[8], const uint8_t* blocks, size_t nblocks) {
    if (nblocks == 0U) return;

    const __m128i shuf_be = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const auto* k_vec = reinterpret_cast<const __m128i*>(kSha256K);

    __m128i s0_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[0]));
    __m128i s1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[4]));
    __m128i abcd = _mm_shuffle_epi32(s0_raw, 0x1B);
    __m128i efgh = _mm_shuffle_epi32(s1_raw, 0x1B);
    __m128i state0 = _mm_unpackhi_epi64(efgh, abcd);  // [A, B, E, F]
    __m128i state1 = _mm_unpacklo_epi64(efgh, abcd);  // [C, D, G, H]

    for (size_t b = 0; b < nblocks; ++b, blocks += 64U) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        const auto* m_in = reinterpret_cast<const __m128i*>(blocks);
        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(m_in + 0), shuf_be);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(m_in + 1), shuf_be);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(m_in + 2), shuf_be);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(m_in + 3), shuf_be);

        __m128i msg, tmp;

        // Rounds 0..3
        msg = _mm_add_epi32(msg0, _mm_load_si128(k_vec + 0));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4..7
        msg = _mm_add_epi32(msg1, _mm_load_si128(k_vec + 1));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 8..11
        msg = _mm_add_epi32(msg2, _mm_load_si128(k_vec + 2));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 12..15
        msg = _mm_add_epi32(msg3, _mm_load_si128(k_vec + 3));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 16..19
        msg = _mm_add_epi32(msg0, _mm_load_si128(k_vec + 4));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 20..23
        msg = _mm_add_epi32(msg1, _mm_load_si128(k_vec + 5));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 24..27
        msg = _mm_add_epi32(msg2, _mm_load_si128(k_vec + 6));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 28..31
        msg = _mm_add_epi32(msg3, _mm_load_si128(k_vec + 7));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 32..35
        msg = _mm_add_epi32(msg0, _mm_load_si128(k_vec + 8));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 36..39
        msg = _mm_add_epi32(msg1, _mm_load_si128(k_vec + 9));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 40..43
        msg = _mm_add_epi32(msg2, _mm_load_si128(k_vec + 10));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 44..47
        msg = _mm_add_epi32(msg3, _mm_load_si128(k_vec + 11));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 48..51
        msg = _mm_add_epi32(msg0, _mm_load_si128(k_vec + 12));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        // Rounds 52..55
        msg = _mm_add_epi32(msg1, _mm_load_si128(k_vec + 13));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56..59
        msg = _mm_add_epi32(msg2, _mm_load_si128(k_vec + 14));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60..63
        msg = _mm_add_epi32(msg3, _mm_load_si128(k_vec + 15));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    const __m128i abcd_out = _mm_unpackhi_epi64(state1, state0);
    const __m128i efgh_out = _mm_unpacklo_epi64(state1, state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), _mm_shuffle_epi32(abcd_out, 0x1B));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), _mm_shuffle_epi32(efgh_out, 0x1B));
}

#if defined(ARCHZKP_POP_NO_AVX)
#pragma GCC pop_options
#undef ARCHZKP_POP_NO_AVX
#endif
#endif

// Self-contained FIPS 180-4 SHA-256 (zero external library dependencies, with Intel SHA-NI acceleration)
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667U;
        state_[1] = 0xbb67ae85U;
        state_[2] = 0x3c6ef372U;
        state_[3] = 0xa54ff53aU;
        state_[4] = 0x510e527fU;
        state_[5] = 0x9b05688cU;
        state_[6] = 0x1f83d9abU;
        state_[7] = 0x5be0cd19U;
        bit_len_ = 0ULL;
        buf_len_ = 0U;
    }

    void update(const uint8_t* data, size_t len) {
        size_t i = 0;
        if (buf_len_ > 0U) {
            while (i < len && buf_len_ < 64U) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64U) {
                compress_blocks(buf_, 1U);
                bit_len_ += 512ULL;
                buf_len_ = 0U;
            }
        }
        const size_t nblocks = (len - i) >> 6U;
        if (nblocks > 0U) {
            compress_blocks(data + i, nblocks);
            bit_len_ += static_cast<uint64_t>(nblocks) * 512ULL;
            i += nblocks * 64U;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    void update_u64_block_le(const uint64_t vals[8]) {
        if constexpr (std::endian::native == std::endian::little) {
            if (buf_len_ == 0U) {
                compress_blocks(reinterpret_cast<const uint8_t*>(vals), 1U);
                bit_len_ += 512ULL;
                return;
            }
            update(reinterpret_cast<const uint8_t*>(vals), 64U);
        } else {
            uint8_t blk[64];
            for (size_t j = 0; j < 8U; ++j) {
                const uint64_t u = vals[j];
                for (int k = 0; k < 8; ++k) {
                    blk[j * 8U + static_cast<size_t>(k)] = static_cast<uint8_t>((u >> (8 * k)) & 0xFFULL);
                }
            }
            update(blk, 64U);
        }
    }

    void update_u64_blocks_le(const uint64_t* vals, size_t count) {
        if constexpr (std::endian::native == std::endian::little) {
            if (buf_len_ == 0U && (count & 7U) == 0U) {
                const size_t nblocks = count >> 3U;
                compress_blocks(reinterpret_cast<const uint8_t*>(vals), nblocks);
                bit_len_ += static_cast<uint64_t>(nblocks) * 512ULL;
                return;
            }
            update(reinterpret_cast<const uint8_t*>(vals), count * sizeof(uint64_t));
        } else {
            size_t i = 0;
            for (; i + 8U <= count; i += 8U) {
                update_u64_block_le(vals + i);
            }
            for (; i < count; ++i) {
                uint8_t b[8];
                const uint64_t u = vals[i];
                for (int k = 0; k < 8; ++k) {
                    b[k] = static_cast<uint8_t>((u >> (8 * k)) & 0xFFULL);
                }
                update(b, 8U);
            }
        }
    }

    void update_i64_blocks_le(const int64_t* vals, size_t count) {
        if constexpr (std::endian::native == std::endian::little) {
            if (buf_len_ == 0U && (count & 7U) == 0U) {
                const size_t nblocks = count >> 3U;
                compress_blocks(reinterpret_cast<const uint8_t*>(vals), nblocks);
                bit_len_ += static_cast<uint64_t>(nblocks) * 512ULL;
                return;
            }
            update(reinterpret_cast<const uint8_t*>(vals), count * sizeof(int64_t));
        } else {
            size_t i = 0;
            uint64_t tmp[8];
            for (; i + 8U <= count; i += 8U) {
                for (size_t j = 0; j < 8U; ++j) {
                    tmp[j] = static_cast<uint64_t>(vals[i + j]);
                }
                update_u64_block_le(tmp);
            }
            for (; i < count; ++i) {
                uint8_t b[8];
                const uint64_t u = static_cast<uint64_t>(vals[i]);
                for (int k = 0; k < 8; ++k) {
                    b[k] = static_cast<uint8_t>((u >> (8 * k)) & 0xFFULL);
                }
                update(b, 8U);
            }
        }
    }

    Digest256 finalize() {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 56U) {
            while (buf_len_ < 64U) {
                buf_[buf_len_++] = 0x00U;
            }
            compress_blocks(buf_, 1U);
            buf_len_ = 0U;
        }
        while (buf_len_ < 56U) {
            buf_[buf_len_++] = 0x00U;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[56U + static_cast<size_t>(7 - i)] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xFFULL);
        }
        compress_blocks(buf_, 1U);

        Digest256 out{};
        for (size_t i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFU);
            out[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFU);
            out[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFU);
            out[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFU);
        }
        return out;
    }

private:
#if defined(ARCHZKP_USE_SHANI)
    void compress_blocks(const uint8_t* blocks, size_t nblocks) {
        if (nblocks == 0U) return;
#if defined(ARCHZKP_SHANI_HAD_AVX)
#if defined(__GNUC__) || defined(__clang__)
        __builtin_ia32_vzeroupper();
#else
        _mm256_zeroupper();
#endif
#endif
        sha256_compress_blocks_shani(state_, blocks, nblocks);
    }
#else
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32U - n));
    }

    void compress_blocks(const uint8_t* blocks, size_t nblocks) {
        for (size_t b = 0; b < nblocks; ++b, blocks += 64U) {
            uint32_t w[64];
            for (int i = 0; i < 16; ++i) {
                w[i] = (static_cast<uint32_t>(blocks[4 * i + 0]) << 24) |
                       (static_cast<uint32_t>(blocks[4 * i + 1]) << 16) |
                       (static_cast<uint32_t>(blocks[4 * i + 2]) << 8) |
                       static_cast<uint32_t>(blocks[4 * i + 3]);
            }
            for (int i = 16; i < 64; ++i) {
                const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }

            uint32_t a = state_[0];
            uint32_t b_s = state_[1];
            uint32_t c = state_[2];
            uint32_t d = state_[3];
            uint32_t e = state_[4];
            uint32_t f = state_[5];
            uint32_t g = state_[6];
            uint32_t h = state_[7];

            for (int i = 0; i < 64; ++i) {
                const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const uint32_t ch = (e & f) ^ ((~e) & g);
                const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
                const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b_s) ^ (a & c) ^ (b_s & c);
                const uint32_t temp2 = S0 + maj;

                h = g;
                g = f;
                f = e;
                e = d + temp1;
                d = c;
                c = b_s;
                b_s = a;
                a = temp1 + temp2;
            }

            state_[0] += a;
            state_[1] += b_s;
            state_[2] += c;
            state_[3] += d;
            state_[4] += e;
            state_[5] += f;
            state_[6] += g;
            state_[7] += h;
        }
    }
#endif

    uint32_t state_[8]{};
    uint64_t bit_len_ = 0ULL;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0U;
};

// Exact IEEE-754 floor(x + 0.5) matching archzkp-toy/arch_zkp/utils.py::round_half_floor_scalar
inline int32_t round_half_floor_f64(double fx) {
    const double t = std::trunc(fx);
    const double r = fx - t;
    if (r >= 0.5) {
        return static_cast<int32_t>(static_cast<int64_t>(t) + 1LL);
    }
    if (r < -0.5) {
        return static_cast<int32_t>(static_cast<int64_t>(t) - 1LL);
    }
    return static_cast<int32_t>(static_cast<int64_t>(t));
}

// Exact integer floor(sqrt(d << 50)) for d in [1, 32768] using portable 128-bit arithmetic.
// Note: d <= 2^15 => d << 50 <= 2^65, so floor(sqrt(d << 50)) <= 6074001000 < 2^33.
inline uint64_t isqrt_d_shl_50(uint32_t d) {
    // Represent N = d * 2^50 as (n_hi, n_lo) = N = n_hi * 2^64 + n_lo
    const uint64_t n_lo = static_cast<uint64_t>(d) << 50;
    const uint64_t n_hi = static_cast<uint64_t>(d) >> 14;

    // Compare (x * x) <= (n_hi, n_lo) for 0 <= x < 2^34
    auto sq_le_n = [n_hi, n_lo](uint64_t x) -> bool {
        // Compute x * x in 128 bits via 32-bit limbs: x = x_hi * 2^32 + x_lo
        const uint64_t x_lo = x & 0xFFFFFFFFULL;
        const uint64_t x_hi = x >> 32;
        const uint64_t p0 = x_lo * x_lo;
        const uint64_t p1 = x_lo * x_hi;
        const uint64_t p2 = x_hi * x_hi;

        const uint64_t mid = p1 << 33;  // 2 * x_lo * x_hi * 2^32 (low 64 bits)
        const uint64_t sq_lo = p0 + mid;
        const uint64_t carry0 = (sq_lo < p0) ? 1ULL : 0ULL;
        const uint64_t sq_hi = p2 + (p1 >> 31) + carry0;

        return (sq_hi < n_hi) || (sq_hi == n_hi && sq_lo <= n_lo);
    };

    uint64_t lo = 0ULL;
    uint64_t hi = (1ULL << 33);  // 2^33 = 8,589,934,592 > sqrt(2^65) = 6,074,001,000.95
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
        if (sq_le_n(mid)) {
            lo = mid;
        } else {
            hi = mid - 1ULL;
        }
    }
    return lo;
}

PublicLuts build_public_luts() {
    PublicLuts luts;

    static constexpr uint32_t kChunk = 2048U;  // 256 SHA-256 blocks = 16 KiB L1-hot stack buffer
    static_assert(T_FN_SILU_SIZE % kChunk == 0U);
    static_assert(T_FN_EXP18_SIZE % kChunk == 0U);
    static_assert(T_FN_COS_SIZE % kChunk == 0U);
    static_assert(T_FN_SIN_SIZE % kChunk == 0U);
    static_assert(T_FN_ACTIVE_ROWS % kChunk == 0U);
    static_assert((T_FN_TOTAL_SIZE - T_FN_ACTIVE_ROWS) % kChunk == 0U);
    static_assert(T_NORM_SCALE_MAX_DIM % kChunk == 0U);

    luts.t_u16.resize(T_U16_SIZE);
    luts.t_fn_out.assign(T_FN_TOTAL_SIZE, 0);
    luts.t_norm_scale.resize(static_cast<size_t>(T_NORM_SCALE_MAX_DIM) + 1U, 0ULL);

    auto fill_tables_slice = [&](uint32_t worker_id, uint32_t num_workers) {
        auto range_of = [&](uint32_t total) -> std::pair<uint32_t, uint32_t> {
            const uint32_t beg = static_cast<uint32_t>((static_cast<uint64_t>(total) * worker_id) / num_workers);
            const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * (worker_id + 1U)) / num_workers);
            return {beg, end};
        };

        // 1. T_u16: 65,536 entries [0..65535]
        {
            const auto [b, e] = range_of(T_U16_SIZE);
            for (uint32_t i = b; i < e; ++i) {
                luts.t_u16[i] = i;
            }
        }

        // 2. T_fn Segment 1: SILU (0..131071)
        {
            const auto [b, e] = range_of(T_FN_SILU_SIZE);
            for (uint32_t i = b; i < e; ++i) {
                const int32_t x_hat = static_cast<int32_t>(i) - 65536;
                const double xf = static_cast<double>(x_hat);
                const double val = xf / (1.0 + std::exp(-xf / 4096.0));
                luts.t_fn_out[T_FN_SILU_OFFSET + static_cast<size_t>(i)] = round_half_floor_f64(val);
            }
        }

        // 2. T_fn Segment 2: EXP18 (131072..196607)
        {
            const auto [b, e] = range_of(T_FN_EXP18_SIZE);
            for (uint32_t u = b; u < e; ++u) {
                const double uf = static_cast<double>(u);
                const double val = static_cast<double>(1U << 18) * std::exp(-uf / 4096.0);
                luts.t_fn_out[T_FN_EXP18_OFFSET + u] = round_half_floor_f64(val);
            }
        }

        // 2. T_fn Segments 3 & 4: COS & SIN (196608..327679)
        {
            static constexpr double kPi = 3.141592653589793238462643383279502884;
            const auto [b, e] = range_of(T_FN_COS_SIZE);
            for (uint32_t phi = b; phi < e; ++phi) {
                const double angle = (2.0 * kPi) * static_cast<double>(phi) / 65536.0;
                luts.t_fn_out[T_FN_COS_OFFSET + phi] = round_half_floor_f64(4096.0 * std::cos(angle));
                luts.t_fn_out[T_FN_SIN_OFFSET + phi] = round_half_floor_f64(4096.0 * std::sin(angle));
            }
        }

        // 3. T_norm_scale: index d in [1..32768] -> exact_norm_scale(d)
        {
            const auto [b, e] = range_of(T_NORM_SCALE_MAX_DIM);
            for (uint32_t idx = b; idx < e; ++idx) {
                const uint32_t d = idx + 1U;
                luts.t_norm_scale[d] = (isqrt_d_shl_50(d) + 1ULL) >> 1;
            }
        }
    };

    auto hash_const_i64 = [](Sha256& h, int64_t val, uint32_t count) {
        alignas(64) int64_t buf[kChunk];
        for (uint32_t j = 0U; j < kChunk; ++j) {
            buf[j] = val;
        }
        for (uint32_t done = 0U; done < count; done += kChunk) {
            h.update_i64_blocks_le(buf, kChunk);
        }
    };

    auto hash_iota_i64 = [](Sha256& h, int64_t start, uint32_t count) {
        alignas(64) int64_t buf[kChunk];
        for (uint32_t done = 0U; done < count; done += kChunk) {
            const int64_t base = start + static_cast<int64_t>(done);
            for (uint32_t j = 0U; j < kChunk; ++j) {
                buf[j] = base + static_cast<int64_t>(j);
            }
            h.update_i64_blocks_le(buf, kChunk);
        }
    };

    // Hash canonical T_fn prefix (fn_tag, fn_idx) — pure constants, independent of t_fn_out
    auto hash_t_fn_prefix = [&](Sha256& h) {
        // fn_tag
        hash_const_i64(h, 1LL, T_FN_SILU_SIZE);
        hash_const_i64(h, 2LL, T_FN_EXP18_SIZE);
        hash_const_i64(h, 3LL, T_FN_COS_SIZE);
        hash_const_i64(h, 4LL, T_FN_SIN_SIZE);
        hash_const_i64(h, 0LL, T_FN_TOTAL_SIZE - T_FN_ACTIVE_ROWS);
        // fn_idx
        hash_iota_i64(h, 0LL, T_FN_SILU_SIZE);
        hash_iota_i64(h, 0LL, T_FN_EXP18_SIZE);
        hash_iota_i64(h, 0LL, T_FN_COS_SIZE);
        hash_iota_i64(h, 0LL, T_FN_SIN_SIZE);
        hash_const_i64(h, 0LL, T_FN_TOTAL_SIZE - T_FN_ACTIVE_ROWS);
    };

    // Hash canonical T_fn suffix (fn_val from luts.t_fn_out, mu_fn) and finalize
    auto hash_t_fn_suffix = [&](Sha256& h) -> Digest256 {
        // fn_val
        alignas(64) int64_t buf[kChunk];
        const int32_t* fn_out = luts.t_fn_out.data();
        for (uint32_t base = 0U; base < T_FN_TOTAL_SIZE; base += kChunk) {
            for (uint32_t j = 0U; j < kChunk; ++j) {
                buf[j] = static_cast<int64_t>(fn_out[base + j]);
            }
            h.update_i64_blocks_le(buf, kChunk);
        }
        // mu_fn
        hash_const_i64(h, 1LL, T_FN_ACTIVE_ROWS);
        hash_const_i64(h, 0LL, T_FN_TOTAL_SIZE - T_FN_ACTIVE_ROWS);
        return h.finalize();
    };

    // Hash canonical T_norm_scale over (norm_dim[1..32768], norm_scale[1..32768]) as <i8
    auto hash_t_norm_scale = [&]() -> Digest256 {
        Sha256 h;
        hash_iota_i64(h, 1LL, T_NORM_SCALE_MAX_DIM);
        h.update_u64_blocks_le(&luts.t_norm_scale[1], T_NORM_SCALE_MAX_DIM);
        return h.finalize();
    };

#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    const int n_threads = std::min(std::max(max_t, 1), 8);
    if (n_threads >= 2) {
        Sha256 h_fn;
        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            const int n_active = omp_get_num_threads();
            if (n_active >= 2) {
                // Overlap constant fn_tag + fn_idx SHA-256 (8 MiB on thread 0) with parallel table generation!
                if (tid == 0) {
                    hash_t_fn_prefix(h_fn);
                } else {
                    fill_tables_slice(static_cast<uint32_t>(tid - 1), static_cast<uint32_t>(n_active - 1));
                }
                #pragma omp barrier
                if (tid == 0) {
                    luts.t_fn_sha256 = hash_t_fn_suffix(h_fn);
                } else if (tid == 1) {
                    luts.t_norm_scale_sha256 = hash_t_norm_scale();
                }
            } else {
                fill_tables_slice(0U, 1U);
                hash_t_fn_prefix(h_fn);
                luts.t_fn_sha256 = hash_t_fn_suffix(h_fn);
                luts.t_norm_scale_sha256 = hash_t_norm_scale();
            }
        }
    } else
#endif
    {
        fill_tables_slice(0U, 1U);
        Sha256 h_fn;
        hash_t_fn_prefix(h_fn);
        luts.t_fn_sha256 = hash_t_fn_suffix(h_fn);
        luts.t_norm_scale_sha256 = hash_t_norm_scale();
    }

    // Self-verify pinned digests against archzkp-toy immediately upon singleton construction
    const std::string fn_hex = digest256_to_hex(luts.t_fn_sha256);
    if (fn_hex != EXPECTED_T_FN_SHA256) {
        throw std::runtime_error("PublicLuts T_fn SHA-256 mismatch: got " + fn_hex +
                                 ", expected " + EXPECTED_T_FN_SHA256);
    }
    const std::string norm_hex = digest256_to_hex(luts.t_norm_scale_sha256);
    if (norm_hex != EXPECTED_T_NORM_SCALE_SHA256) {
        throw std::runtime_error("PublicLuts T_norm_scale SHA-256 mismatch: got " + norm_hex +
                                 ", expected " + EXPECTED_T_NORM_SCALE_SHA256);
    }

    return luts;
}

}  // namespace

uint64_t exact_norm_scale(uint32_t eff_dim) {
    if (eff_dim < 1U || eff_dim > T_NORM_SCALE_MAX_DIM) {
        throw std::out_of_range("exact_norm_scale eff_dim out of [1, 32768]");
    }
    return (isqrt_d_shl_50(eff_dim) + 1ULL) >> 1;
}

std::string digest256_to_hex(const Digest256& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i + 0] = kHex[(digest[i] >> 4) & 0x0FU];
        s[2 * i + 1] = kHex[digest[i] & 0x0FU];
    }
    return s;
}

const PublicLuts& PublicLuts::instance() {
    // C++11+ guarantees thread-safe initialization of function-local statics
    static const PublicLuts kInstance = build_public_luts();
    return kInstance;
}

int32_t PublicLuts::lookup_silu(int32_t x_q12) const {
    if (x_q12 < -65536) {
        return 0;
    }
    if (x_q12 > 65535) {
        return x_q12;
    }
    return t_fn_out[T_FN_SILU_OFFSET + static_cast<size_t>(x_q12 + 65536)];
}

int32_t PublicLuts::lookup_exp18(int32_t d_q12) const {
    if (d_q12 < 0) {
        throw std::invalid_argument("PublicLuts::lookup_exp18 expects non-negative d_q12");
    }
    if (d_q12 >= static_cast<int32_t>(T_FN_EXP18_SIZE)) {
        return 0;
    }
    return t_fn_out[T_FN_EXP18_OFFSET + static_cast<size_t>(d_q12)];
}

int32_t PublicLuts::lookup_cos(uint32_t idx17) const {
    if (idx17 >= T_FN_COS_SIZE) {
        throw std::out_of_range("PublicLuts::lookup_cos phase index out of [0, 65536)");
    }
    return t_fn_out[T_FN_COS_OFFSET + idx17];
}

int32_t PublicLuts::lookup_sin(uint32_t idx17) const {
    if (idx17 >= T_FN_SIN_SIZE) {
        throw std::out_of_range("PublicLuts::lookup_sin phase index out of [0, 65536)");
    }
    return t_fn_out[T_FN_SIN_OFFSET + idx17];
}

uint64_t PublicLuts::lookup_norm_scale(uint32_t eff_dim) const {
    if (eff_dim < 1U || eff_dim > T_NORM_SCALE_MAX_DIM) {
        throw std::out_of_range("PublicLuts::lookup_norm_scale eff_dim out of [1, 32768]");
    }
    return t_norm_scale[eff_dim];
}

}  // namespace archzkp
