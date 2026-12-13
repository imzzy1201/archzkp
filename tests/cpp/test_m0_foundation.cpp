#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace archzkp;

    // 1. Fixed-point round-shift & signed_to_fp_raw checks
    ARCHZKP_CHECK(sat_round_shift12(0) == 0);
    ARCHZKP_CHECK(sat_round_shift12(2047) == 0);
    ARCHZKP_CHECK(sat_round_shift12(2048) == 1);
    ARCHZKP_CHECK(sat_round_shift12(-2048) == 0);
    ARCHZKP_CHECK(sat_round_shift12(-2049) == -1);
    ARCHZKP_CHECK(sat_round_shift12(1LL << 45) == INT24_MAX);
    ARCHZKP_CHECK(sat_round_shift12(-(1LL << 45)) == INT24_MIN);
    ARCHZKP_CHECK(sat_round_shift12(INT64_MAX) == INT24_MAX);
    ARCHZKP_CHECK(sat_round_shift12(INT64_MAX - 100) == INT24_MAX);
    ARCHZKP_CHECK(sat_round_shift12(INT64_MIN) == INT24_MIN);
    ARCHZKP_CHECK(signed_to_fp_raw(0) == 0ULL);
    ARCHZKP_CHECK(signed_to_fp_raw(1) == 1ULL);
    ARCHZKP_CHECK(signed_to_fp_raw(-1) == GOLDILOCKS_P - 1ULL);
    ARCHZKP_CHECK(signed_to_fp_raw(INT64_MIN) == GOLDILOCKS_P - (1ULL << 63));

    // 2. Tier & 44-table static schema checks
    for (const char* tid : {"TINY", "SMALL", "1B", "8B"}) {
        const auto tier = TierConfig::get(tid);
        const auto schema = build_static_table_schema(tier);
        ARCHZKP_CHECK(schema.size() == NUM_STATIC_TABLES);
        ARCHZKP_CHECK(tier.G_norm >= tier.B_norm);
    }

    // 3. Dual security regime checks (rho = 1/8, 28-bit PoW, 4-bit union slack <= 16 domains -> q=126 CA, q=210 d/3)
    const auto ca = RegimeParams::make_production(SecurityRegime::CA_D2, 28);
    const auto d3 = RegimeParams::make_production(SecurityRegime::STRICT_D3, 28);
    ARCHZKP_CHECK(ca.q_pcs == 126U && ca.cap_depth == 6U);
    ARCHZKP_CHECK(d3.q_pcs == 210U && d3.cap_depth == 7U);

    // 4. SessionDims (including 64-bit T_tri for T >= 65536) & overflow guards
    const auto sdims = SessionDims::compute(/*prompt_len=*/500, /*response_len=*/20, /*T_max=*/262144);
    ARCHZKP_CHECK(sdims.L_seq == 519U && sdims.T == 1024U && sdims.K_pad == 32U && sdims.T_tri == 1048576ULL);
    const auto sdims_long = SessionDims::compute(/*prompt_len=*/32769, /*response_len=*/1, /*T_max=*/262144);
    ARCHZKP_CHECK(sdims_long.T == 65536U && sdims_long.T_tri == (1ULL << 32));
    const auto sdims_max = SessionDims::compute(/*prompt_len=*/262143, /*response_len=*/1, /*T_max=*/262144);
    ARCHZKP_CHECK(sdims_max.T == 262144U && sdims_max.T_tri == (1ULL << 36));

    bool threw_pow2 = false;
    try { (void)next_pow2_u64((1ULL << 63) + 1ULL); } catch (const std::overflow_error&) { threw_pow2 = true; }
    ARCHZKP_CHECK(threw_pow2);

    bool threw_tok = false;
    try { (void)TokenizerDims::from_v_tok(0xFFFFFFFFU, 128U); } catch (const std::overflow_error&) { threw_tok = true; }
    ARCHZKP_CHECK(threw_tok);

    BinaryWriter w;
    w.write_fixed_magic(AZKP_MODEL_MAGIC);
    w.write_string("1B");
    w.write_u64_le(GOLDILOCKS_P);
    w.write_i32_le(-8388608);
    w.write_fp_raw(GOLDILOCKS_P - 1ULL);

    BinaryReader r(w.data());
    r.expect_fixed_magic(AZKP_MODEL_MAGIC);
    ARCHZKP_CHECK(r.read_string() == "1B");
    ARCHZKP_CHECK(r.read_u64_le() == GOLDILOCKS_P);
    ARCHZKP_CHECK(r.read_i32_le() == -8388608);
    ARCHZKP_CHECK(r.read_fp_raw() == GOLDILOCKS_P - 1ULL);
    ARCHZKP_CHECK(r.eof());

    BinaryWriter w_bad;
    w_bad.write_u64_le(GOLDILOCKS_P);
    BinaryReader r_bad(w_bad.data());
    bool threw_noncanon = false;
    try { (void)r_bad.read_fp_raw(); } catch (const std::runtime_error&) { threw_noncanon = true; }
    ARCHZKP_CHECK(threw_noncanon);

    std::cout << "[PASS] test_m0_foundation (44-table schema, dual regimes q=126/210, binary IO)\n";
    return 0;
}
