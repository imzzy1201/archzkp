#include "archzkp/common/luts.hpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// Portable 128-bit square comparison: returns -1 if x^2 < (d<<50), 0 if equal, +1 if x^2 > (d<<50)
int cmp_sq_vs_d_shl_50(uint64_t x, uint32_t d) {
    const uint64_t n_lo = static_cast<uint64_t>(d) << 50;
    const uint64_t n_hi = static_cast<uint64_t>(d) >> 14;

    const uint64_t x_lo = x & 0xFFFFFFFFULL;
    const uint64_t x_hi = x >> 32;
    const uint64_t p0 = x_lo * x_lo;
    const uint64_t p1 = x_lo * x_hi;
    const uint64_t p2 = x_hi * x_hi;

    const uint64_t mid = p1 << 33;
    const uint64_t sq_lo = p0 + mid;
    const uint64_t carry0 = (sq_lo < p0) ? 1ULL : 0ULL;
    const uint64_t sq_hi = p2 + (p1 >> 31) + carry0;

    if (sq_hi < n_hi) return -1;
    if (sq_hi > n_hi) return 1;
    if (sq_lo < n_lo) return -1;
    if (sq_lo > n_lo) return 1;
    return 0;
}

}  // namespace

int main() {
    using namespace archzkp;

    // 1. Thread-safe lazy singleton initialization
    std::vector<const PublicLuts*> ptrs(4, nullptr);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 4; ++i) {
        threads.emplace_back([&ptrs, i]() {
            ptrs[i] = &PublicLuts::instance();
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    const PublicLuts& luts = PublicLuts::instance();
    for (size_t i = 0; i < 4; ++i) {
        ARCHZKP_CHECK(ptrs[i] == &luts);
    }

    // 2. T_u16 checks
    ARCHZKP_CHECK(luts.t_u16.size() == T_U16_SIZE);
    for (uint32_t i = 0; i < T_U16_SIZE; ++i) {
        ARCHZKP_CHECK(luts.t_u16[i] == i);
    }

    // 3. T_fn size, padding, and exact SHA-256 match against archzkp-toy
    ARCHZKP_CHECK(luts.t_fn_out.size() == T_FN_TOTAL_SIZE);
    for (uint32_t i = T_FN_ACTIVE_ROWS; i < T_FN_TOTAL_SIZE; ++i) {
        ARCHZKP_CHECK(luts.t_fn_out[i] == 0);
    }
    const std::string fn_hex = digest256_to_hex(luts.t_fn_sha256);
    ARCHZKP_CHECK(fn_hex == EXPECTED_T_FN_SHA256);

    const std::string norm_hex = digest256_to_hex(luts.t_norm_scale_sha256);
    ARCHZKP_CHECK(norm_hex == EXPECTED_T_NORM_SCALE_SHA256);

    // 4. lookup_silu boundary & clamping behavior (identical to archzkp-toy eval_silu_q12)
    ARCHZKP_CHECK(luts.lookup_silu(-1000000) == 0);
    ARCHZKP_CHECK(luts.lookup_silu(-65537) == 0);
    ARCHZKP_CHECK(luts.lookup_silu(-65536) == 0);
    ARCHZKP_CHECK(luts.lookup_silu(-4096) == -1102);
    ARCHZKP_CHECK(luts.lookup_silu(0) == 0);
    ARCHZKP_CHECK(luts.lookup_silu(4096) == 2994);
    ARCHZKP_CHECK(luts.lookup_silu(65535) == 65535);
    ARCHZKP_CHECK(luts.lookup_silu(65536) == 65536);
    ARCHZKP_CHECK(luts.lookup_silu(1000000) == 1000000);

    // 5. lookup_exp18 boundary & error behavior (identical to archzkp-toy eval_exp18)
    ARCHZKP_CHECK(luts.lookup_exp18(0) == 262144);
    ARCHZKP_CHECK(luts.lookup_exp18(4096) == 96437);
    ARCHZKP_CHECK(luts.lookup_exp18(65535) == 0);
    ARCHZKP_CHECK(luts.lookup_exp18(65536) == 0);
    ARCHZKP_CHECK(luts.lookup_exp18(500000) == 0);
    bool exp_threw = false;
    try {
        (void)luts.lookup_exp18(-1);
    } catch (const std::invalid_argument&) {
        exp_threw = true;
    }
    ARCHZKP_CHECK(exp_threw);

    // 6. lookup_cos & lookup_sin cardinal points & bounds
    ARCHZKP_CHECK(luts.lookup_cos(0) == 4096 && luts.lookup_sin(0) == 0);
    ARCHZKP_CHECK(luts.lookup_cos(16384) == 0 && luts.lookup_sin(16384) == 4096);
    ARCHZKP_CHECK(luts.lookup_cos(32768) == -4096 && luts.lookup_sin(32768) == 0);
    ARCHZKP_CHECK(luts.lookup_cos(49152) == 0 && luts.lookup_sin(49152) == -4096);

    bool cos_threw = false;
    try {
        (void)luts.lookup_cos(65536);
    } catch (const std::out_of_range&) {
        cos_threw = true;
    }
    ARCHZKP_CHECK(cos_threw);

    bool sin_threw = false;
    try {
        (void)luts.lookup_sin(65536);
    } catch (const std::out_of_range&) {
        sin_threw = true;
    }
    ARCHZKP_CHECK(sin_threw);

    // 7. T_norm_scale exact verification across d = 0..2048 and up to 32768
    ARCHZKP_CHECK(luts.t_norm_scale.size() == T_NORM_SCALE_MAX_DIM + 1U);
    ARCHZKP_CHECK(luts.t_norm_scale[0] == 0ULL);
    ARCHZKP_CHECK(luts.lookup_norm_scale(1) == (1ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(4) == (2ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(16) == (4ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(64) == (8ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(256) == (16ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(1024) == (32ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(2048) == 759250125ULL);
    ARCHZKP_CHECK(luts.lookup_norm_scale(4096) == (64ULL << 24));
    ARCHZKP_CHECK(luts.lookup_norm_scale(32768) == 3037000500ULL);

    // Exhaustive mathematical midpoint proof check for every d in [1..32768]:
    // s = floor(2^24 * sqrt(d) + 0.5) <=> (2s - 1)^2 < d * 2^50 < (2s + 1)^2
    uint64_t prev_s = 0ULL;
    for (uint32_t d = 1; d <= T_NORM_SCALE_MAX_DIM; ++d) {
        const uint64_t s = luts.lookup_norm_scale(d);
        ARCHZKP_CHECK(s == luts.t_norm_scale[d]);
        ARCHZKP_CHECK(s == exact_norm_scale(d));
        ARCHZKP_CHECK(s > prev_s);
        ARCHZKP_CHECK(cmp_sq_vs_d_shl_50(2ULL * s - 1ULL, d) < 0);
        ARCHZKP_CHECK(cmp_sq_vs_d_shl_50(2ULL * s + 1ULL, d) > 0);
        prev_s = s;
    }

    bool norm_low_threw = false;
    try {
        (void)luts.lookup_norm_scale(0);
    } catch (const std::out_of_range&) {
        norm_low_threw = true;
    }
    ARCHZKP_CHECK(norm_low_threw);

    bool norm_high_threw = false;
    try {
        (void)luts.lookup_norm_scale(32769);
    } catch (const std::out_of_range&) {
        norm_high_threw = true;
    }
    ARCHZKP_CHECK(norm_high_threw);

    std::cout << "[PASS] test_m0_common_luts (T_u16=65536, T_fn SHA-256=" << fn_hex
              << ", T_norm_scale SHA-256=" << norm_hex << ")\n";
    return 0;
}
