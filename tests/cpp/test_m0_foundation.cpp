#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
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

    // 3. Dual security regime checks (rho = 1/8, 28-bit PoW, 6-bit 46-domain union/discrete slack -> q=128 CA, q=214 d/3)
    const auto ca = RegimeParams::make_production(SecurityRegime::CA_D2, 28);
    const auto d3 = RegimeParams::make_production(SecurityRegime::STRICT_D3, 28);
    ARCHZKP_CHECK(ca.q_pcs == 128U && ca.cap_depth == 7U);
    ARCHZKP_CHECK(d3.q_pcs == 214U && d3.cap_depth == 7U);

    // Exhaustive sweep: ALL 33 pow_bits in [0..32] MUST clear > 128.00 discrete bits across all 46 RS domains
    // (11 Setup + 15 Link + 20 Online) at min_n = 4096!
    for (uint32_t pb = 0U; pb <= 32U; ++pb) {
        for (const auto reg_enum : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
            const auto rp = RegimeParams::make_production(reg_enum, pb);
            const double rho = 1.0 / static_cast<double>(rp.rs_rate_inv);
            const double delta_cont = (reg_enum == SecurityRegime::CA_D2) ? ((1.0 - rho) / 2.0) : ((1.0 - rho) / 3.0);
            const double delta_disc = delta_cont - (1.0 / 4096.0);
            const double disc_bits_46 =
                static_cast<double>(rp.q_pcs) * (-std::log2(1.0 - delta_disc)) +
                static_cast<double>(pb) - std::log2(46.0);
            ARCHZKP_CHECK(disc_bits_46 > 128.0);
        }
    }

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

    // 5. Pre-allocation BinaryReader::load_file_exact & load_file_bounded checks
    {
        const auto tmp_path = std::filesystem::temp_directory_path() /
                              ("archzkp_m0_io_" +
                               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
        w.save_to_file(tmp_path.string());
        const size_t exact_sz = w.size();

        const auto ok_exact = BinaryReader::load_file_exact(tmp_path.string(), exact_sz);
        ARCHZKP_CHECK(ok_exact == w.data());

        bool threw_under = false, threw_over = false, threw_bounded = false;
        try { (void)BinaryReader::load_file_exact(tmp_path.string(), exact_sz - 1ULL); }
        catch (const std::runtime_error&) { threw_under = true; }
        try { (void)BinaryReader::load_file_exact(tmp_path.string(), exact_sz + 1ULL); }
        catch (const std::runtime_error&) { threw_over = true; }
        ARCHZKP_CHECK(threw_under && threw_over);

        const auto ok_bounded = BinaryReader::load_file_bounded(tmp_path.string(), exact_sz);
        ARCHZKP_CHECK(ok_bounded == w.data());
        try { (void)BinaryReader::load_file_bounded(tmp_path.string(), exact_sz - 1ULL); }
        catch (const std::runtime_error&) { threw_bounded = true; }
        ARCHZKP_CHECK(threw_bounded);

        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    }

    std::cout << "[PASS] test_m0_foundation (44-table schema, dual regimes q=128/214 h=7, 46-domain >=128b, binary IO)\n";
    return 0;
}
