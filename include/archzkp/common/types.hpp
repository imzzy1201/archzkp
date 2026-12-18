#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define ARCHZKP_HOST_DEV __host__ __device__
#define ARCHZKP_FORCE_INLINE __forceinline__
#else
#define ARCHZKP_HOST_DEV
#define ARCHZKP_FORCE_INLINE inline
#endif

// Release-safe assertion macro (never stripped by -DNDEBUG)
#define ARCHZKP_CHECK(cond)                                                                      \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            throw std::runtime_error(std::string("ARCHZKP_CHECK failed: ") + #cond + " at " +   \
                                     __FILE__ + ":" + std::to_string(__LINE__));                 \
        }                                                                                        \
    } while (0)

namespace archzkp {

// Goldilocks prime: P = 2^64 - 2^32 + 1 = 0xFFFFFFFF00000001
inline constexpr uint64_t GOLDILOCKS_P = 0xFFFFFFFF00000001ULL;
// EPS = 2^32 - 1 = 0xFFFFFFFF, satisfying 2^64 == EPS (mod P) and 2^128 == -2^32 (mod P)
inline constexpr uint64_t GOLDILOCKS_EPS = 0xFFFFFFFFULL;
// Multiplicative generator g = 7 of F_P^*; primitive 2^32-th root of unity omega_{2^32} = 7^(2^32 - 1) mod P
inline constexpr uint64_t GOLDILOCKS_GEN = 7ULL;
inline constexpr uint64_t GOLDILOCKS_TWO_ADICITY = 32ULL;

// Protocol domain-separation & container format tags (ARCHZKP-PROD-V3)
inline constexpr const char* PROTOCOL_VERSION = "ARCHZKP-PROD-V3";
inline constexpr const char* DOMAIN_SETUP_TRANSCRIPT = "AZKP_PROD_SU2";
inline constexpr const char* DOMAIN_LINK_TRANSCRIPT  = "AZKP_PROD_LK2";
inline constexpr const char* DOMAIN_INFER_TRANSCRIPT = "AZKP_PROD_IN2";
inline constexpr const char* DOMAIN_CM_DIGEST        = "AZKP_PROD_CMDIG2";

// Q12.12 fixed-point constants & saturating integer bounds
inline constexpr int32_t Q12_SHIFT = 12;
inline constexpr int64_t Q12_ONE   = 1LL << 12;  // 4096
inline constexpr int64_t Q12_HALF  = 1LL << 11;  // 2048

inline constexpr int64_t INT20_MIN = -(1LL << 19);         // -524,288
inline constexpr int64_t INT20_MAX = (1LL << 19) - 1LL;    // +524,287
inline constexpr int64_t INT24_MIN = -(1LL << 23);         // -8,388,608
inline constexpr int64_t INT24_MAX = (1LL << 23) - 1LL;    // +8,388,607

inline constexpr uint32_t T_U16_SIZE = 1U << 16;           // 65,536
inline constexpr uint32_t T_U12_SIZE = 1U << 12;           // 4,096
inline constexpr uint32_t T_FN_BANK_SIZE = 1U << 17;       // 131,072 per bank
inline constexpr uint32_t T_FN_TOTAL_SIZE = 4U * T_FN_BANK_SIZE;  // 524,288 (SILU, EXP18, COS, SIN)

using Digest256 = std::array<uint8_t, 32>;
using Salt128   = std::array<uint8_t, 16>;
using Seed256   = std::array<uint8_t, 32>;

enum class SecurityRegime : uint8_t {
    // [BCIKS20] Theorem 1.2 Unique-Decoding Correlated Agreement: delta = (1 - rho) / 2
    CA_D2 = 0,
    // [AHIV17] / Ligerito Elementary Unconditional Distance Bound: delta = (1 - rho) / 3
    STRICT_D3 = 1,
    // [BCHKS25] Theorem 4.6 Johnson List-Decoding Proximity Gap + 1 Masked OOD Sample:
    //   delta = 1 - sqrt(rho) - eta (with eta = sqrt(rho) / 20 => delta = 1 - 1.05 * sqrt(rho))
    JOHNSON_OOD = 2,
};

inline const char* regime_to_string(SecurityRegime r) {
    switch (r) {
        case SecurityRegime::CA_D2:       return "ca";
        case SecurityRegime::STRICT_D3:   return "d3";
        case SecurityRegime::JOHNSON_OOD: return "johnson";
    }
    throw std::invalid_argument("Unknown SecurityRegime");
}

inline SecurityRegime parse_regime(const std::string& s) {
    if (s == "ca" || s == "CA" || s == "d2") return SecurityRegime::CA_D2;
    if (s == "d3" || s == "D3" || s == "strict") return SecurityRegime::STRICT_D3;
    if (s == "johnson" || s == "JOHNSON" || s == "johnson_ood" || s == "ood") return SecurityRegime::JOHNSON_OOD;
    throw std::invalid_argument("Unsupported SecurityRegime: " + s + " (expected 'ca', 'd3', or 'johnson')");
}

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE int64_t clamp_int24(int64_t v) {
    if (v < INT24_MIN) return INT24_MIN;
    if (v > INT24_MAX) return INT24_MAX;
    return v;
}

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE int64_t clamp_int20(int64_t v) {
    if (v < INT20_MIN) return INT20_MIN;
    if (v > INT20_MAX) return INT20_MAX;
    return v;
}

// Arithmetic floor((acc + 2048) / 4096) saturated to [INT24_MIN, INT24_MAX] without signed overflow UB
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE int32_t sat_round_shift12(int64_t acc) {
    constexpr int64_t POS_SAT_THRESH = (INT24_MAX << Q12_SHIFT) - Q12_HALF;  // 34,359,732,224
    constexpr int64_t NEG_SAT_THRESH = (INT24_MIN << Q12_SHIFT) - Q12_HALF;  // -34,359,740,416
    if (acc >= POS_SAT_THRESH) return static_cast<int32_t>(INT24_MAX);
    if (acc <= NEG_SAT_THRESH) return static_cast<int32_t>(INT24_MIN);
    const int64_t shifted = (acc + Q12_HALF) >> Q12_SHIFT;
    return static_cast<int32_t>(clamp_int24(shifted));
}

// Canonical conversion from signed int64 (|v| < P/2) to canonical Goldilocks residue in [0, P)
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE uint64_t signed_to_fp_raw(int64_t v) {
    if (v >= 0) {
        const uint64_t u = static_cast<uint64_t>(v);
        return (u >= GOLDILOCKS_P) ? (u % GOLDILOCKS_P) : u;
    } else {
        // Avoid UB on INT64_MIN
        const uint64_t mag = static_cast<uint64_t>(-(v + 1)) + 1ULL;
        const uint64_t rem = (mag >= GOLDILOCKS_P) ? (mag % GOLDILOCKS_P) : mag;
        return (rem == 0ULL) ? 0ULL : (GOLDILOCKS_P - rem);
    }
}

}  // namespace archzkp
