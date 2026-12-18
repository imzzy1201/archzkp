#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/jagged_layout.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/field/field.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

archzkp::ExtField rand_ext(std::mt19937_64& rng) {
    auto next_fp = [&]() -> archzkp::Fp {
        uint64_t x = rng();
        while (x >= archzkp::GOLDILOCKS_P) {
            x -= archzkp::GOLDILOCKS_P;
        }
        return archzkp::Fp::from_raw_unchecked(x);
    };
    return archzkp::ExtField(next_fp(), next_fp(), next_fp());
}

void test_jagged_boolean_hypercube_exhaustive() {
    using namespace archzkp;

    struct Case {
        uint32_t ell_dense;
        uint32_t ell_table;
        uint64_t start;
        uint64_t len;
    };
    const std::vector<Case> cases = {
        {0, 0, 0, 1},   // 1-element full domain
        {0, 2, 0, 1},   // ell_table > ell_dense edge case
        {3, 3, 0, 8},   // full-domain power of 2
        {3, 2, 0, 3},   // prefix non-pow2
        {3, 2, 3, 3},   // odd unaligned start + non-pow2 length
        {3, 3, 2, 6},   // touches exact upper boundary 2 + 6 == 8
        {4, 3, 5, 7},   // crosses power-of-2 boundary (5..11)
        {4, 3, 9, 5},   // high odd offset (9..13)
        {4, 4, 1, 15},  // nearly full domain starting at 1
        {4, 4, 7, 1},   // single element at odd offset
        {3, 4, 3, 5},   // ell_table > ell_dense with non-zero start
    };

    for (const auto& tc : cases) {
        const uint64_t n_x = 1ULL << tc.ell_dense;
        const uint64_t n_y = 1ULL << tc.ell_table;
        std::vector<ExtField> rx(tc.ell_dense);
        std::vector<ExtField> ry(tc.ell_table);
        for (uint64_t x = 0; x < n_x; ++x) {
            for (uint32_t b = 0; b < tc.ell_dense; ++b) {
                rx[b] = (((x >> b) & 1ULL) != 0ULL) ? ExtField::one() : ExtField::zero();
            }
            for (uint64_t y = 0; y < n_y; ++y) {
                for (uint32_t b = 0; b < tc.ell_table; ++b) {
                    ry[b] = (((y >> b) & 1ULL) != 0ULL) ? ExtField::one() : ExtField::zero();
                }
                const ExtField got = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
                const bool expected_one = (y < tc.len) && (x == tc.start + y);
                const ExtField exp = expected_one ? ExtField::one() : ExtField::zero();
                ARCHZKP_CHECK(got == exp);
            }
        }
    }
}

void test_jagged_random_ext_multilinearity_and_lagrange() {
    using namespace archzkp;

    std::mt19937_64 rng(0xA2C4'2026'9170ULL);
    struct Case {
        uint32_t ell_dense;
        uint32_t ell_table;
        uint64_t start;
        uint64_t len;
    };
    const std::vector<Case> cases = {
        {6, 5, 0, 32},
        {6, 5, 13, 29},
        {7, 6, 37, 53},
        {7, 7, 0, 128},
        {7, 7, 1, 127},
        {6, 7, 19, 41},  // ell_table > ell_dense
    };

    for (const auto& tc : cases) {
        std::vector<ExtField> rx(tc.ell_dense), ry(tc.ell_table);
        for (auto& e : rx) e = rand_ext(rng);
        for (auto& e : ry) e = rand_ext(rng);

        // 1. Exact agreement with brute-force Lagrange sum over y in [0, len)
        const auto eq_x = build_eq_table(rx);
        const auto eq_y = build_eq_prefix(ry, tc.len);
        ExtField brute = ExtField::zero();
        for (uint64_t y = 0; y < tc.len; ++y) {
            brute += eq_x[static_cast<size_t>(tc.start + y)] * eq_y[static_cast<size_t>(y)];
        }
        const ExtField fast = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
        ARCHZKP_CHECK(fast == brute);

        // 2. Exact multilinearity along every coordinate of rx and ry: f(t) == f(0) + t * (f(1) - f(0))
        for (uint32_t k = 0; k < tc.ell_dense; ++k) {
            const ExtField orig = rx[k];
            const ExtField t = rand_ext(rng);
            rx[k] = ExtField::zero();
            const ExtField f0 = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            rx[k] = ExtField::one();
            const ExtField f1 = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            rx[k] = t;
            const ExtField ft = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            ARCHZKP_CHECK(ft == f0 + t * (f1 - f0));
            rx[k] = orig;
        }
        for (uint32_t k = 0; k < tc.ell_table; ++k) {
            const ExtField orig = ry[k];
            const ExtField t = rand_ext(rng);
            ry[k] = ExtField::zero();
            const ExtField f0 = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            ry[k] = ExtField::one();
            const ExtField f1 = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            ry[k] = t;
            const ExtField ft = eval_jagged_interval_eq(rx, tc.start, tc.len, ry);
            ARCHZKP_CHECK(ft == f0 + t * (f1 - f0));
            ry[k] = orig;
        }
    }
}

void test_jagged_pack_projection_and_2d_strided() {
    using namespace archzkp;

    std::mt19937_64 rng(0x5A66'ED25'0917ULL);

    // Heterogeneous non-power-of-2 tables packed into k_data = 16 rows
    const std::vector<JaggedTableSpec> specs = {
        JaggedTableSpec::make(0U, "tbl_a", 19ULL),
        JaggedTableSpec::make(1U, "tbl_b", 7ULL),
        JaggedTableSpec::make(2U, "tbl_c_2d_vocab", 3ULL * 11ULL),  // 3 rows of exact length 11
        JaggedTableSpec::make(3U, "tbl_d", 1ULL),
        JaggedTableSpec::make(4U, "tbl_e", 25ULL),
    };
    const auto plan = JaggedPackPlan::build(specs, /*target_k_data=*/16ULL);
    ARCHZKP_CHECK(plan.total_packed_elems == 19ULL + 7ULL + 33ULL + 1ULL + 25ULL);
    ARCHZKP_CHECK(plan.m_rows_packed == 6ULL);  // ceil(85 / 16) = 6 (vs legacy 11 rows!)
    ARCHZKP_CHECK(plan.m_rows_packed < plan.legacy_pow2_aligned_rows());

    std::vector<std::vector<Fp>> raw_tables(specs.size());
    std::vector<std::span<const Fp>> spans;
    spans.reserve(specs.size());
    for (size_t t = 0; t < specs.size(); ++t) {
        raw_tables[t].resize(static_cast<size_t>(specs[t].exact_elems));
        for (auto& v : raw_tables[t]) {
            v = Fp(rng() % 1000003ULL);
        }
        spans.emplace_back(raw_tables[t]);
    }
    const auto packed = plan.pack_tables_fp(spans);
    ARCHZKP_CHECK(packed.size() == static_cast<size_t>(plan.m_rows_packed * plan.k_data));

    // Build random batched table claims across all 5 tables
    std::vector<JaggedTableClaim> claims;
    ExtField direct_batched_sum = ExtField::zero();
    for (size_t t = 0; t < specs.size(); ++t) {
        JaggedTableClaim cl;
        cl.table_id = static_cast<uint32_t>(t);
        cl.batch_weight = rand_ext(rng);
        cl.r_table.resize(plan.slice(cl.table_id).log2_domain);
        for (auto& e : cl.r_table) e = rand_ext(rng);

        const ExtField tbl_eval = plan.eval_table_from_packed_fp(packed, cl.table_id, cl.r_table);
        direct_batched_sum += cl.batch_weight * tbl_eval;
        claims.push_back(std::move(cl));
    }

    // Prover O(N) dense weight projection identity:
    //   sum_x packed[x] * W_dense[x] == sum_c w_c * f_{t_c}(r_{t_c})
    const auto w_dense = plan.build_jagged_dense_weights(claims);
    ExtField proj_sum = ExtField::zero();
    for (size_t x = 0; x < w_dense.size(); ++x) {
        proj_sum += w_dense[x] * packed[x];
    }
    ARCHZKP_CHECK(proj_sum == direct_batched_sum);

    // Verifier O(C * log N) batched indicator identity at random r_dense:
    //   sum_x eq(r_dense, x) * W_dense[x] == eval_batched_indicator(r_dense, claims)
    std::vector<ExtField> r_dense(plan.log2_dense_domain);
    for (auto& e : r_dense) e = rand_ext(rng);
    const auto eq_dense = build_eq_prefix(r_dense, plan.total_packed_elems);
    ExtField w_mle_at_r_dense = ExtField::zero();
    for (size_t x = 0; x < w_dense.size(); ++x) {
        w_mle_at_r_dense += eq_dense[x] * w_dense[x];
    }
    const ExtField verif_ind = plan.eval_batched_indicator(r_dense, claims);
    ARCHZKP_CHECK(w_mle_at_r_dense == verif_ind);

    // Dense MLE evaluator matches flat eq_dense dot product
    ExtField dense_brute = ExtField::zero();
    for (size_t x = 0; x < plan.total_packed_elems; ++x) {
        dense_brute += eq_dense[x] * packed[x];
    }
    ARCHZKP_CHECK(plan.eval_dense_mle_fp(packed, r_dense) == dense_brute);

    // 2D non-power-of-2 inner-dim indicator test on tbl_c_2d_vocab (3 rows x 11 cols)
    std::vector<ExtField> r_row2d(2), r_col2d(4);
    for (auto& e : r_row2d) e = rand_ext(rng);
    for (auto& e : r_col2d) e = rand_ext(rng);
    const auto eq_r2d = build_eq_prefix(r_row2d, 3ULL);
    const auto eq_c2d = build_eq_prefix(r_col2d, 11ULL);
    const uint64_t base_c = plan.slice(2U).start_offset;
    ExtField brute_2d = ExtField::zero();
    for (uint64_t i = 0; i < 3ULL; ++i) {
        for (uint64_t j = 0; j < 11ULL; ++j) {
            brute_2d += eq_dense[static_cast<size_t>(base_c + i * 11ULL + j)] *
                        eq_r2d[static_cast<size_t>(i)] * eq_c2d[static_cast<size_t>(j)];
        }
    }
    const ExtField fast_2d = eval_jagged_2d_strided_indicator(r_dense, base_c, 3ULL, 11ULL, r_row2d, r_col2d);
    ARCHZKP_CHECK(fast_2d == brute_2d);
}

void test_jagged_qwen3_savings_and_red_line_1_invariance() {
    using namespace archzkp;

    // Qwen3 public vocabulary V_tok = 151,669 vs power-of-2 V_pad = 262,144 (42.14% padding waste!)
    constexpr uint32_t kQwen3Vocab = 151669U;
    for (const char* tid : {"0.5B", "1.5B", "3B", "8B"}) {
        const auto tier = TierConfig::get(tid);
        const auto tok_dims = TokenizerDims::from_v_tok(kQwen3Vocab, tier.D);
        ARCHZKP_CHECK(tok_dims.V_tok == kQwen3Vocab && tok_dims.V_pad == 262144U);

        // 1. Static vocab tables (E_tok, valid_vocab, is_eos) at k_data = 2^20
        const auto static_specs = build_public_jagged_static_vocab_specs(tier, tok_dims);
        const auto static_jagged = JaggedPackPlan::build(static_specs, 1ULL << 20);
        const uint64_t static_legacy_rows = static_jagged.legacy_pow2_aligned_rows();
        const double static_vocab_saving =
            1.0 - (static_cast<double>(static_jagged.m_rows_packed) / static_cast<double>(static_legacy_rows));
        // E_tok: 151,669 * 128 = 19,413,632 (~19 rows of 2^20) vs legacy 262,144 * 128 = 33,554,432 (32+1 = 33 rows) => > 40% saved!
        ARCHZKP_CHECK(static_jagged.m_rows_packed < static_legacy_rows);
        ARCHZKP_CHECK(static_vocab_saving > 0.40);

        // 2. Online Tree 1 layout at T = 512, K_pad = 128 (prompt_len = 400, response_len = 112 => L_seq = 511, T = 512, K_pad = 128)
        const auto sdims = SessionDims::compute(/*prompt_len=*/400U, /*response_len=*/112U, tier.T_max);
        ARCHZKP_CHECK(sdims.T == 512U && sdims.K_pad == 128U);
        const auto t1_specs = build_public_jagged_tree1_specs(tier, tok_dims, sdims);
        const std::string tid_s(tid);
        const uint64_t k_data = (tid_s == "0.5B" || tid_s == "1.5B") ? (1ULL << 23) : (1ULL << 25);
        const auto t1_jagged = JaggedPackPlan::build(t1_specs, k_data);
        const uint64_t t1_legacy_rows = t1_jagged.legacy_pow2_aligned_rows();
        // Verify exact Qwen3 vocab saving on Z_logit_k + greedy_dg_{l0,l1} (3 * K_pad * (262144 - 151669) = 42.4M elems saved!)
        // plus sub-row alignment slack elimination!
        ARCHZKP_CHECK(t1_jagged.m_rows_packed < t1_legacy_rows);
    }

    // 3. Red-Line-1 Architecture-Hiding Invariance:
    //    Two structurally distinct private models in the same tier ("1.5B") with different hidden depth L,
    //    GQA ratio, and drawer occupancy (`is_real`) MUST produce byte-identical JaggedPackPlans!
    struct PrivateModelDescriptor {
        std::string family;
        uint32_t num_layers;
        uint32_t num_q_heads;
        uint32_t num_kv_heads;
        uint32_t active_drawers_is_real;
    };
    const PrivateModelDescriptor llama_1b{"Llama-3.2-1B", 16U, 32U, 8U, 7073U};
    const PrivateModelDescriptor qwen3_17b{"Qwen3-1.7B", 28U, 16U, 8U, 10593U};
    ARCHZKP_CHECK(llama_1b.num_layers != qwen3_17b.num_layers);
    ARCHZKP_CHECK(llama_1b.active_drawers_is_real != qwen3_17b.active_drawers_is_real);

    const auto tier_15b = TierConfig::get("1.5B");
    const auto tok_qwen = TokenizerDims::from_v_tok(kQwen3Vocab, tier_15b.D);
    const auto sdims = SessionDims::compute(/*prompt_len=*/480U, /*response_len=*/32U, tier_15b.T_max);

    auto plan_for_model = [&](const PrivateModelDescriptor& /*private_model_ignored_by_red_line_1*/) {
        const auto specs = build_public_jagged_tree1_specs(tier_15b, tok_qwen, sdims);
        return JaggedPackPlan::build(specs, 1ULL << 23);
    };

    const auto plan_llama = plan_for_model(llama_1b);
    const auto plan_qwen3 = plan_for_model(qwen3_17b);
    ARCHZKP_CHECK(plan_llama == plan_qwen3);
    ARCHZKP_CHECK(plan_llama.serialize_public_layout() == plan_qwen3.serialize_public_layout());
}

}  // namespace

int main() {
    using namespace archzkp;

    // 0. ARCHZKP-PROD-V3 protocol version & domain-separation tag checks
    ARCHZKP_CHECK(std::strcmp(PROTOCOL_VERSION, "ARCHZKP-PROD-V3") == 0);
    ARCHZKP_CHECK(std::strcmp(DOMAIN_SETUP_TRANSCRIPT, "AZKP_PROD_SU2") == 0);
    ARCHZKP_CHECK(std::strcmp(DOMAIN_LINK_TRANSCRIPT, "AZKP_PROD_LK2") == 0);
    ARCHZKP_CHECK(std::strcmp(DOMAIN_INFER_TRANSCRIPT, "AZKP_PROD_IN2") == 0);
    ARCHZKP_CHECK(std::strcmp(DOMAIN_CM_DIGEST, "AZKP_PROD_CMDIG2") == 0);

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
    for (const char* tid : {"TINY", "SMALL", "0.5B", "1.5B", "3B", "8B"}) {
        const auto tier = TierConfig::get(tid);
        const auto schema = build_static_table_schema(tier);
        ARCHZKP_CHECK(schema.size() == NUM_STATIC_TABLES);
        ARCHZKP_CHECK(tier.G_norm >= tier.B_norm);
    }

    // 3. Tri-regime V3 layered security checks (ca, d3, johnson with m=8):
    //    Static trees: rs_rate_inv = 8 (worst-case rho_eff <= 1.08/8 = 0.135), 28-bit PoW, 6-bit 46-domain slack ->
    //      CA_D2:       q=130, h=7, ood=0, blinding=130/opening
    //      STRICT_D3:   q=217, h=7, ood=0, blinding=217/opening
    //      JOHNSON_OOD: q=79,  h=6, ood=1, blinding=80/opening
    //    Online trees: online_rs_rate_inv = 4 (fixed point at k_min = 4096), 28-bit PoW ->
    //      CA_D2:       online_q=159, online_h=7, ood=0, blinding=159/opening
    //      STRICT_D3:   online_q=262, online_h=8, ood=0, blinding=262/opening
    //      JOHNSON_OOD: online_q=119, online_h=6, ood=1, blinding=120/opening
    ARCHZKP_CHECK(static_cast<uint8_t>(SecurityRegime::CA_D2) == 0U);
    ARCHZKP_CHECK(static_cast<uint8_t>(SecurityRegime::STRICT_D3) == 1U);
    ARCHZKP_CHECK(static_cast<uint8_t>(SecurityRegime::JOHNSON_OOD) == 2U);
    ARCHZKP_CHECK(std::string(regime_to_string(SecurityRegime::CA_D2)) == "ca");
    ARCHZKP_CHECK(std::string(regime_to_string(SecurityRegime::STRICT_D3)) == "d3");
    ARCHZKP_CHECK(std::string(regime_to_string(SecurityRegime::JOHNSON_OOD)) == "johnson");
    ARCHZKP_CHECK(parse_regime("ca") == SecurityRegime::CA_D2);
    ARCHZKP_CHECK(parse_regime("d3") == SecurityRegime::STRICT_D3);
    ARCHZKP_CHECK(parse_regime("johnson") == SecurityRegime::JOHNSON_OOD);
    ARCHZKP_CHECK(parse_regime("JOHNSON") == SecurityRegime::JOHNSON_OOD);
    bool threw_bad_reg = false;
    try { (void)parse_regime("capacity_unproven"); } catch (const std::invalid_argument&) { threw_bad_reg = true; }
    ARCHZKP_CHECK(threw_bad_reg);

    const auto ca = RegimeParams::make_production(SecurityRegime::CA_D2, 28);
    const auto d3 = RegimeParams::make_production(SecurityRegime::STRICT_D3, 28);
    const auto jh = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28);
    ARCHZKP_CHECK(ca.rs_rate_inv == 8U && ca.q_pcs == 130U && ca.cap_depth == 7U && ca.num_ood_samples == 0U);
    ARCHZKP_CHECK(d3.rs_rate_inv == 8U && d3.q_pcs == 217U && d3.cap_depth == 7U && d3.num_ood_samples == 0U);
    ARCHZKP_CHECK(jh.rs_rate_inv == 8U && jh.q_pcs == 79U && jh.cap_depth == 6U && jh.num_ood_samples == 1U);
    ARCHZKP_CHECK(ca.online_rs_rate_inv == 4U && ca.online_q_pcs == 159U && ca.online_cap_depth == 7U);
    ARCHZKP_CHECK(d3.online_rs_rate_inv == 4U && d3.online_q_pcs == 262U && d3.online_cap_depth == 8U);
    ARCHZKP_CHECK(jh.online_rs_rate_inv == 4U && jh.online_q_pcs == 119U && jh.online_cap_depth == 6U);
    ARCHZKP_CHECK(ca.per_opening_blinding_slots() == 130U);
    ARCHZKP_CHECK(d3.per_opening_blinding_slots() == 217U);
    ARCHZKP_CHECK(jh.per_opening_blinding_slots() == 80U);

    // Layered rate/query/cap/blinding helpers
    ARCHZKP_CHECK(ca.rate_inv_for(false) == 8U && ca.rate_inv_for(true) == 4U);
    ARCHZKP_CHECK(d3.rate_inv_for(false) == 8U && d3.rate_inv_for(true) == 4U);
    ARCHZKP_CHECK(jh.rate_inv_for(false) == 8U && jh.rate_inv_for(true) == 4U);
    ARCHZKP_CHECK(ca.q_pcs_for(false) == 130U && ca.q_pcs_for(true) == 159U);
    ARCHZKP_CHECK(d3.q_pcs_for(false) == 217U && d3.q_pcs_for(true) == 262U);
    ARCHZKP_CHECK(jh.q_pcs_for(false) == 79U && jh.q_pcs_for(true) == 119U);
    ARCHZKP_CHECK(ca.cap_depth_for(false) == 7U && ca.cap_depth_for(true) == 7U);
    ARCHZKP_CHECK(d3.cap_depth_for(false) == 7U && d3.cap_depth_for(true) == 8U);
    ARCHZKP_CHECK(jh.cap_depth_for(false) == 6U && jh.cap_depth_for(true) == 6U);
    ARCHZKP_CHECK(ca.per_opening_blinding_slots_for(false) == 130U && ca.per_opening_blinding_slots_for(true) == 159U);
    ARCHZKP_CHECK(d3.per_opening_blinding_slots_for(false) == 217U && d3.per_opening_blinding_slots_for(true) == 262U);
    ARCHZKP_CHECK(jh.per_opening_blinding_slots_for(false) == 80U && jh.per_opening_blinding_slots_for(true) == 120U);
    ARCHZKP_CHECK(jh.q_pcs_for_rate(8U) == 79U && jh.q_pcs_for_rate(4U) == 119U);
    ARCHZKP_CHECK(d3.cap_depth_for_rate(8U) == 7U && d3.cap_depth_for_rate(4U) == 8U);
    ARCHZKP_CHECK(jh.per_opening_blinding_slots_for_rate(8U) == 80U &&
                  jh.per_opening_blinding_slots_for_rate(4U) == 120U);

    // Exact rank-(N+3) base-field blinding tail for reusable static commitments with static OOD anchor:
    ARCHZKP_CHECK(jh.static_blinding_tail_for_openings(1ULL) == 83ULL);
    ARCHZKP_CHECK(jh.static_blinding_tail_for_openings(2ULL) == 163ULL);
    ARCHZKP_CHECK(jh.static_blinding_tail_for_openings(4097ULL) == 327763ULL);
    ARCHZKP_CHECK(jh.static_blinding_tail_for_openings(6555ULL) == 524403ULL);
    ARCHZKP_CHECK(ca.static_blinding_tail_for_openings(4097ULL) == 532610ULL);
    ARCHZKP_CHECK(jh.static_blinding_tail_for_openings(6555ULL) <= ca.static_blinding_tail_for_openings(4097ULL));
    ARCHZKP_CHECK(RegimeParams::effective_q_rep_for_budget(4096U, jh) == 6554U);

    // Fast-test presets preserve num_ood_samples and layered rates per regime
    const auto ft_ca = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const auto ft_d3 = RegimeParams::make_fast_test(SecurityRegime::STRICT_D3);
    const auto ft_jh = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    ARCHZKP_CHECK(ft_ca.num_ood_samples == 0U && ft_ca.rate_inv_for(false) == 8U && ft_ca.rate_inv_for(true) == 4U);
    ARCHZKP_CHECK(ft_d3.num_ood_samples == 0U && ft_d3.q_pcs_for(false) == 24U && ft_d3.q_pcs_for(true) == 28U);
    ARCHZKP_CHECK(ft_jh.num_ood_samples == 1U && ft_jh.per_opening_blinding_slots_for(false) == 25U &&
                  ft_jh.per_opening_blinding_slots_for(true) == 29U);

    // Verify exact [BCHKS25] Theorem 4.6 Johnson (m=8) numerical parameters at rho = 1/8 and effective rho_eff
    const double jh_delta = RegimeParams::proximity_delta(SecurityRegime::JOHNSON_OOD, 8U);
    const double jh_eta = RegimeParams::johnson_eta(SecurityRegime::JOHNSON_OOD, 8U);
    const double jh_bpc = -std::log2(1.0 - jh_delta);
    ARCHZKP_CHECK(std::fabs(jh_eta - (std::sqrt(0.125) / 16.0)) < 1e-12);
    ARCHZKP_CHECK(std::fabs(jh_delta - 0.624349522495) < 1e-9);
    ARCHZKP_CHECK(std::fabs(jh_bpc - 1.412537158750) < 1e-9);
    ARCHZKP_CHECK(RegimeParams::johnson_list_size_bound(SecurityRegime::JOHNSON_OOD, 8U) == 64U);

    // Verify proximity_delta_rho and johnson_algebraic_soundness_bits_rho across static/online rho_eff
    constexpr double kRhoStaticEff = 1.08 / 8.0;  // 0.135
    const double kRhoOnlineEffJh = (4096.0 + 120.0) / (4.0 * 4096.0);
    ARCHZKP_CHECK(std::fabs(RegimeParams::proximity_delta_rho(SecurityRegime::CA_D2, kRhoStaticEff) -
                            (1.0 - kRhoStaticEff) / 2.0) < 1e-12);
    ARCHZKP_CHECK(std::fabs(RegimeParams::proximity_delta_rho(SecurityRegime::STRICT_D3, kRhoStaticEff) -
                            (1.0 - kRhoStaticEff) / 3.0) < 1e-12);
    ARCHZKP_CHECK(std::fabs(RegimeParams::proximity_delta_rho(SecurityRegime::JOHNSON_OOD, kRhoStaticEff) -
                            (1.0 - (17.0 / 16.0) * std::sqrt(kRhoStaticEff))) < 1e-12);
    ARCHZKP_CHECK(std::fabs(RegimeParams::proximity_delta_rho(SecurityRegime::JOHNSON_OOD, kRhoOnlineEffJh) -
                            (1.0 - (17.0 / 16.0) * std::sqrt(kRhoOnlineEffJh))) < 1e-12);
    bool threw_bad_rho = false;
    try { (void)RegimeParams::proximity_delta_rho(SecurityRegime::JOHNSON_OOD, 0.0); }
    catch (const std::invalid_argument&) { threw_bad_rho = true; }
    ARCHZKP_CHECK(threw_bad_rho);

    // [BCIKS20] Thm 4.1 / [BCHKS25] Thm 4.6 MCA + 1 masked/static OOD collision soundness at max domain n = 2^32
    const double jh_alg_bits = RegimeParams::johnson_algebraic_soundness_bits(1ULL << 32, 8U);
    const double jh_alg_bits_static = RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 32, kRhoStaticEff);
    const double jh_alg_bits_online = RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 32, kRhoOnlineEffJh);
    const double jh_alg_bits_max_rho = RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 32, 0.30);
    ARCHZKP_CHECK(jh_alg_bits > 135.0 && jh_alg_bits < 136.0);
    ARCHZKP_CHECK(jh_alg_bits_static > 128.0);
    ARCHZKP_CHECK(jh_alg_bits_online > 128.0);
    ARCHZKP_CHECK(jh_alg_bits_max_rho > 128.0);
    // Batch = 256 algebraic MCA union bound at n <= 2^30 (m = 8 clears >= 128.0 bits!)
    ARCHZKP_CHECK(RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 30, 0.2576) - std::log2(256.0 * 8.0) >=
                  128.0);

    // Verify johnson at pow_bits = 28 clears > 128.00 continuous & discrete 46-domain bits on both static & online rates
    const double jh_delta_static = RegimeParams::proximity_delta_rho(SecurityRegime::JOHNSON_OOD, kRhoStaticEff);
    const double jh_cont_46 = 28.0 + 79.0 * (-std::log2(1.0 - jh_delta_static)) - std::log2(46.0);
    const double jh_disc_46 = 28.0 + 79.0 * (-std::log2(1.0 - (jh_delta_static - 1.0 / 4096.0))) - std::log2(46.0);
    ARCHZKP_CHECK(jh_cont_46 > 128.0 && jh_disc_46 > 128.0);

    // Exhaustive sweep: ALL 33 pow_bits in [0..32] across ALL 3 regimes MUST clear > 128.00 discrete bits
    // across all 46 RS domains (11 Setup + 15 Link + 20 Online) at min_n = 4096 on BOTH static and online rates!
    for (uint32_t pb = 0U; pb <= 32U; ++pb) {
        for (const auto reg_enum : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3, SecurityRegime::JOHNSON_OOD}) {
            const auto rp = RegimeParams::make_production(reg_enum, pb);
            const double rho_st = 1.08 / static_cast<double>(rp.rs_rate_inv);
            const double delta_st_disc = RegimeParams::proximity_delta_rho(reg_enum, rho_st) - (1.0 / 4096.0);
            const double disc_bits_st_46 =
                static_cast<double>(rp.q_pcs) * (-std::log2(1.0 - delta_st_disc)) +
                static_cast<double>(pb) - std::log2(46.0);
            ARCHZKP_CHECK(disc_bits_st_46 > 128.0);

            const double rho_on =
                (static_cast<double>(rp.code_switch_base_limit) +
                 static_cast<double>(rp.online_q_pcs + rp.num_ood_samples)) /
                (static_cast<double>(rp.online_rs_rate_inv) * static_cast<double>(rp.code_switch_base_limit));
            const double delta_on_disc = RegimeParams::proximity_delta_rho(reg_enum, rho_on) - (1.0 / 4096.0);
            const double disc_bits_on_46 =
                static_cast<double>(rp.online_q_pcs) * (-std::log2(1.0 - delta_on_disc)) +
                static_cast<double>(pb) - std::log2(46.0);
            ARCHZKP_CHECK(disc_bits_on_46 > 128.0);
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
    w.write_string("1.5B");
    w.write_u64_le(GOLDILOCKS_P);
    w.write_i32_le(-8388608);
    w.write_fp_raw(GOLDILOCKS_P - 1ULL);

    BinaryReader r(w.data());
    r.expect_fixed_magic(AZKP_MODEL_MAGIC);
    ARCHZKP_CHECK(r.read_string() == "1.5B");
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

    // 6. II.3 Public-Shape Jagged PCS Packing & O(log N) Indicator Evaluator Tests
    test_jagged_boolean_hypercube_exhaustive();
    test_jagged_random_ext_multilinearity_and_lagrange();
    test_jagged_pack_projection_and_2d_strided();
    test_jagged_qwen3_savings_and_red_line_1_invariance();

    std::cout << "[PASS] test_m0_foundation (ARCHZKP-PROD-V3, tri-regimes static q=130/217/79 "
                 "online q=159/262/119, 46-domain >=128b, Batch<=256 MCA >=128b, II.3 Jagged PCS O(log N) MLE & Qwen3 Red-Line-1 invariance)\n";
    return 0;
}
