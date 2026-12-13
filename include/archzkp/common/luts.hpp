#pragma once

#include "archzkp/common/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace archzkp {

// Pinned SHA-256 hex digests matching archzkp-toy/arch_zkp/crypto/public_tables.py
inline constexpr const char* EXPECTED_T_FN_SHA256 =
    "bab8894a34df29c0326a71d0196244d722fc393573edfefdfbe35130329d8641";
inline constexpr const char* EXPECTED_T_NORM_SCALE_SHA256 =
    "344939990e0a2825569abcdacc6da9c2f3f45eaf01dac59a0ba39dc5c537f8a9";

// T_fn physical layout constants (identical to archzkp-toy)
inline constexpr uint32_t T_FN_SILU_OFFSET  = 0U;
inline constexpr uint32_t T_FN_SILU_SIZE    = 131072U;
inline constexpr uint32_t T_FN_EXP18_OFFSET = 131072U;
inline constexpr uint32_t T_FN_EXP18_SIZE   = 65536U;
inline constexpr uint32_t T_FN_COS_OFFSET   = 196608U;
inline constexpr uint32_t T_FN_COS_SIZE     = 65536U;
inline constexpr uint32_t T_FN_SIN_OFFSET   = 262144U;
inline constexpr uint32_t T_FN_SIN_SIZE     = 65536U;
inline constexpr uint32_t T_FN_ACTIVE_ROWS  = 327680U;
inline constexpr uint32_t T_NORM_SCALE_MAX_DIM = 32768U;

// Exact integer computation of round(2^24 * sqrt(d)) = floor(2^24 * sqrt(d) + 0.5)
// for d in [1, 32768], using (isqrt(d << 50) + 1) >> 1 in 128-bit integer arithmetic.
uint64_t exact_norm_scale(uint32_t eff_dim);

// Format a 32-byte digest as lowercase 64-character hex string.
std::string digest256_to_hex(const Digest256& digest);

struct PublicLuts {
    std::vector<uint32_t> t_u16;         // 65,536 entries: t_u16[i] = i
    std::vector<int32_t>  t_fn_out;      // 524,288 entries matching archzkp-toy T_fn fn_val layout
    std::vector<uint64_t> t_norm_scale;  // index d in [0..32768]: t_norm_scale[0]=0, t_norm_scale[d]=exact_norm_scale(d)
    Digest256 t_fn_sha256;               // SHA-256 of canonical T_fn matching archzkp-toy EXPECTED_T_FN_SHA256
    Digest256 t_norm_scale_sha256;       // SHA-256 of canonical T_norm_scale matching archzkp-toy

    static const PublicLuts& instance(); // Thread-safe lazy singleton

    int32_t lookup_silu(int32_t x_q12) const;   // Clamps/indexes identically to archzkp-toy
    int32_t lookup_exp18(int32_t d_q12) const;  // Clamps/indexes identically to archzkp-toy
    int32_t lookup_cos(uint32_t idx17) const;
    int32_t lookup_sin(uint32_t idx17) const;
    uint64_t lookup_norm_scale(uint32_t eff_dim) const;
};

}  // namespace archzkp
