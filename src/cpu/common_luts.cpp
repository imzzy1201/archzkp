#include "archzkp/common/luts.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace archzkp {
namespace {

// Self-contained FIPS 180-4 SHA-256 (zero external library dependencies)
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
        if (buf_len_ > 0) {
            while (i < len && buf_len_ < 64U) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64U) {
                compress(buf_);
                bit_len_ += 512ULL;
                buf_len_ = 0U;
            }
        }
        while (i + 64U <= len) {
            compress(data + i);
            bit_len_ += 512ULL;
            i += 64U;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    void update_i64_le(int64_t val) {
        uint8_t b[8];
        const uint64_t u = static_cast<uint64_t>(val);
        for (int k = 0; k < 8; ++k) {
            b[k] = static_cast<uint8_t>((u >> (8 * k)) & 0xFFULL);
        }
        update(b, 8);
    }

    Digest256 finalize() {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 56U) {
            while (buf_len_ < 64U) {
                buf_[buf_len_++] = 0x00U;
            }
            compress(buf_);
            buf_len_ = 0U;
        }
        while (buf_len_ < 56U) {
            buf_[buf_len_++] = 0x00U;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[56U + static_cast<size_t>(7 - i)] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xFFULL);
        }
        compress(buf_);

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
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32U - n));
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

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

    // 1. T_u16: 65,536 entries [0..65535]
    luts.t_u16.resize(T_U16_SIZE);
    for (uint32_t i = 0; i < T_U16_SIZE; ++i) {
        luts.t_u16[i] = i;
    }

    // 2. T_fn: 524,288 rows matching archzkp-toy/arch_zkp/crypto/public_tables.py
    //    Segment 1 (0..131071):      SILU,  tag=1, idx=x_hat+65536, x_hat in [-65536, 65535]
    //    Segment 2 (131072..196607): EXP18, tag=2, idx=u_hat,       u_hat in [0, 65535]
    //    Segment 3 (196608..262143): COS,   tag=3, idx=phi,         phi   in [0, 65535]
    //    Segment 4 (262144..327679): SIN,   tag=4, idx=phi,         phi   in [0, 65535]
    //    Padding   (327680..524287): zeros, tag=0, idx=0, val=0, mu=0
    luts.t_fn_out.assign(T_FN_TOTAL_SIZE, 0);

    // Segment 1: SILU
    for (int32_t i = 0; i < static_cast<int32_t>(T_FN_SILU_SIZE); ++i) {
        const int32_t x_hat = i - 65536;
        const double xf = static_cast<double>(x_hat);
        const double val = xf / (1.0 + std::exp(-xf / 4096.0));
        luts.t_fn_out[T_FN_SILU_OFFSET + static_cast<size_t>(i)] = round_half_floor_f64(val);
    }

    // Segment 2: EXP18
    for (uint32_t u = 0; u < T_FN_EXP18_SIZE; ++u) {
        const double uf = static_cast<double>(u);
        const double val = static_cast<double>(1U << 18) * std::exp(-uf / 4096.0);
        luts.t_fn_out[T_FN_EXP18_OFFSET + u] = round_half_floor_f64(val);
    }

    // Segments 3 & 4: COS & SIN
    static constexpr double kPi = 3.141592653589793238462643383279502884;
    for (uint32_t phi = 0; phi < T_FN_COS_SIZE; ++phi) {
        const double angle = (2.0 * kPi) * static_cast<double>(phi) / 65536.0;
        luts.t_fn_out[T_FN_COS_OFFSET + phi] = round_half_floor_f64(4096.0 * std::cos(angle));
        luts.t_fn_out[T_FN_SIN_OFFSET + phi] = round_half_floor_f64(4096.0 * std::sin(angle));
    }

    // Compute canonical T_fn SHA-256 over (fn_tag, fn_idx, fn_val, mu_fn) as little-endian int64
    // matching archzkp-toy `_sha256_arrays(fn_tag, fn_idx, fn_val, mu_fn)`.
    {
        Sha256 h;
        // fn_tag
        for (uint32_t i = 0; i < T_FN_TOTAL_SIZE; ++i) {
            int64_t tag = 0;
            if (i < T_FN_EXP18_OFFSET) {
                tag = 1;
            } else if (i < T_FN_COS_OFFSET) {
                tag = 2;
            } else if (i < T_FN_SIN_OFFSET) {
                tag = 3;
            } else if (i < T_FN_ACTIVE_ROWS) {
                tag = 4;
            }
            h.update_i64_le(tag);
        }
        // fn_idx
        for (uint32_t i = 0; i < T_FN_TOTAL_SIZE; ++i) {
            int64_t idx = 0;
            if (i < T_FN_EXP18_OFFSET) {
                idx = static_cast<int64_t>(i);
            } else if (i < T_FN_COS_OFFSET) {
                idx = static_cast<int64_t>(i - T_FN_EXP18_OFFSET);
            } else if (i < T_FN_SIN_OFFSET) {
                idx = static_cast<int64_t>(i - T_FN_COS_OFFSET);
            } else if (i < T_FN_ACTIVE_ROWS) {
                idx = static_cast<int64_t>(i - T_FN_SIN_OFFSET);
            }
            h.update_i64_le(idx);
        }
        // fn_val
        for (uint32_t i = 0; i < T_FN_TOTAL_SIZE; ++i) {
            h.update_i64_le(static_cast<int64_t>(luts.t_fn_out[i]));
        }
        // mu_fn
        for (uint32_t i = 0; i < T_FN_TOTAL_SIZE; ++i) {
            h.update_i64_le(i < T_FN_ACTIVE_ROWS ? 1LL : 0LL);
        }
        luts.t_fn_sha256 = h.finalize();
    }

    // 3. T_norm_scale: index d in [0..32768] (0 unused/0; d in [1..32768] -> exact_norm_scale(d))
    luts.t_norm_scale.resize(static_cast<size_t>(T_NORM_SCALE_MAX_DIM) + 1U, 0ULL);
    for (uint32_t d = 1; d <= T_NORM_SCALE_MAX_DIM; ++d) {
        luts.t_norm_scale[d] = exact_norm_scale(d);
    }

    // Compute canonical T_norm_scale SHA-256 over (norm_dim[1..32768], norm_scale[1..32768]) as <i8
    {
        Sha256 h;
        for (uint32_t d = 1; d <= T_NORM_SCALE_MAX_DIM; ++d) {
            h.update_i64_le(static_cast<int64_t>(d));
        }
        for (uint32_t d = 1; d <= T_NORM_SCALE_MAX_DIM; ++d) {
            h.update_i64_le(static_cast<int64_t>(luts.t_norm_scale[d]));
        }
        luts.t_norm_scale_sha256 = h.finalize();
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
