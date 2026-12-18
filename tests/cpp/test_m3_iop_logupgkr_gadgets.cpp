#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/jagged_layout.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/iop/iop.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(ARCHZKP_CUDA_ENABLED)
namespace archzkp::cuda {
uint64_t cuda_logup_gkr_estimate_compacted_vram_bytes(const GpuLogUpSegmentSource& src,
                                                      uint32_t rebuilt,
                                                      std::span<const Fp> compacted) noexcept;
}
#endif

namespace {

using namespace archzkp;

Seed256 make_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 41U + i * 19U + 3U) & 0xFFU);
    }
    return s;
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void test_gruen_zerocheck_all_modes_and_lazy_broadcast() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    // Domain (8, 16) = 128 elements:
    //   A[8, 16] full-domain, B[8] broadcast on kept_axes={0}, C[16] broadcast on kept_axes={1},
    //   D[8, 16] = A * B * C + physical_index(axis 1) -> degree 3 pointwise relation!
    const std::vector<uint32_t> full_shape = {8, 16};
    const size_t L = 128;
    std::vector<Fp> A(L), B(8), C(16), D(L);
    for (size_t i = 0; i < 8; ++i) B[i] = Fp::from_raw_unchecked(11ULL + i * 3ULL);
    for (size_t j = 0; j < 16; ++j) C[j] = Fp::from_raw_unchecked(7ULL + j * 5ULL);
    for (size_t i = 0; i < 8; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            const size_t idx = i * 16 + j;
            A[idx] = Fp::from_raw_unchecked(100ULL + idx * 17ULL);
            D[idx] = A[idx] * B[i] * C[j] + Fp::from_raw_unchecked(j);
        }
    }

    const std::vector<TableRegistration> regs = {
        TableRegistration::make("A", {8, 16}),
        TableRegistration::make("B", {8}),
        TableRegistration::make("C", {16}),
        TableRegistration::make("D", {8, 16}),
    };
    const auto lay = JointMatrixLayout::build(0, false, regs, 256, 64, reg, true, 256);
    const std::array<std::span<const Fp>, 4> spans = {A, B, C, D};
    const auto tree = JointMasterTree::commit_fp(lay, make_seed(1), spans, false);

    PcsColRef refA{"A", 0, 0, full_shape, {}, false, false, false};
    PcsColRef refB{"B", 0, 1, full_shape, {0}, false, false, false};
    PcsColRef refC{"C", 0, 2, full_shape, {1}, false, false, false};
    PcsColRef refD{"D", 0, 3, full_shape, {}, false, false, false};
    const std::array<PcsColRef, 4> pcols = {refA, refB, refC, refD};
    const std::array<PublicCol, 1> pubcols = {PublicCol::physical_index(full_shape, {1}, "j_idx")};

    // Verify lazy broadcast bit_dep_mask: axis 1 (16 -> bits 0..3), axis 0 (8 -> bits 4..6)
    ARCHZKP_CHECK(refA.bit_dep_mask() == 0b1111111ULL);
    ARCHZKP_CHECK(refB.bit_dep_mask() == 0b1110000ULL);
    ARCHZKP_CHECK(refC.bit_dep_mask() == 0b0001111ULL);
    ARCHZKP_CHECK(pubcols[0].bit_dep_mask() == 0b0001111ULL);

    PointwisePolyCallback cb_deg3;
    cb_deg3.degree = 3U;
    cb_deg3.priv_degree = 3U;
    cb_deg3.eval_fp = [](const Fp* p, const Fp* b) -> Fp {
        return p[0] * p[1] * p[2] + b[0] - p[3];
    };
    cb_deg3.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField {
        return p[0] * p[1] * p[2] + b[0] - p[3];
    };

    // Also test SUM mode with h(1) omitted: sum_x (A[x] * B[i] * C[j]) == target_sum
    Fp sum_abc = Fp::zero();
    for (size_t i = 0; i < 8; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            sum_abc += A[i * 16 + j] * B[i] * C[j];
        }
    }
    PointwisePolyCallback cb_sum;
    cb_sum.degree = 3U;
    cb_sum.priv_degree = 3U;
    cb_sum.eval_fp = [](const Fp* p, const Fp*) -> Fp { return p[0] * p[1] * p[2]; };
    cb_sum.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] * p[1] * p[2]; };
    LinearForm sum_target;
    sum_target.add_const(ExtField(sum_abc));

    Transcript tr_p("M3_GRUEN_TEST");
    ProverPcsSession pcs_p(reg, make_seed(2), false);
    pcs_p.register_tree(&tree, &tr_p);

    auto [zp_pw, out_pw] = prove_gruen_zerocheck(
        "pw_deg3", ZeroCheckMode::POINTWISE, full_shape, pcols, pubcols, cb_deg3, pcs_p, tr_p);
    auto [zp_sum, out_sum] = prove_gruen_zerocheck(
        "sum_deg3", ZeroCheckMode::SUM, full_shape, std::span<const PcsColRef>(pcols.data(), 3),
        {}, cb_sum, pcs_p, tr_p, &sum_target);

    // Check exact h(1)-omitted wire sizes!
    BinaryWriter bw_pw, bw_sum;
    zp_pw.serialize(bw_pw);
    zp_sum.serialize(bw_sum);
    ARCHZKP_CHECK(bw_pw.size() == ZeroCheckProof::exact_wire_bytes(7U, 3U, 3U, 4U));
    ARCHZKP_CHECK(bw_sum.size() == ZeroCheckProof::exact_wire_bytes(7U, 3U, 3U, 3U));

    const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

    auto verify_run = [&](const ZeroCheckProof& cand_pw, const ZeroCheckProof& cand_sum,
                          const BatSigmaPcsProof& cand_pcs) {
        Transcript tr_v("M3_GRUEN_TEST");
        VerifierPcsSession pcs_v(reg);
        pcs_v.register_tree(tree.commitment(), &tr_v);
        verify_gruen_zerocheck("pw_deg3", ZeroCheckMode::POINTWISE, full_shape, pcols, pubcols,
                               cb_deg3, cand_pw, pcs_v, tr_v);
        verify_gruen_zerocheck("sum_deg3", ZeroCheckMode::SUM, full_shape,
                               std::span<const PcsColRef>(pcols.data(), 3), {},
                               cb_sum, cand_sum, pcs_v, tr_v, &sum_target);
        pcs_v.finalize_and_verify(cand_pcs, tr_v);
        return tr_v.state();
    };

    BinaryReader br_pw(bw_pw.data()), br_sum(bw_sum.data());
    const auto parsed_pw = ZeroCheckProof::deserialize(br_pw, ZeroCheckMode::POINTWISE, 7U, 3U, 3U, 4U);
    const auto parsed_sum = ZeroCheckProof::deserialize(br_sum, ZeroCheckMode::SUM, 7U, 3U, 3U, 3U);
    ARCHZKP_CHECK(br_pw.eof() && br_sum.eof());

    ARCHZKP_CHECK(verify_run(parsed_pw, parsed_sum, pcs_prf) == tr_p.state());

    // Tamper checks (hs, round_scalars, y_coeffs, end_values)
    {
        auto bad = parsed_pw;
        bad.hs += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { verify_run(bad, parsed_sum, pcs_prf); }));
    }
    {
        auto bad = parsed_pw;
        bad.round_scalars[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { verify_run(bad, parsed_sum, pcs_prf); }));
    }
    {
        auto bad = parsed_pw;
        bad.y_coeffs[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { verify_run(bad, parsed_sum, pcs_prf); }));
    }
    {
        auto bad = parsed_sum;
        bad.end_values[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { verify_run(parsed_pw, bad, pcs_prf); }));
    }
    std::cout << "  [OK] Delayed-Extension Gruen ZeroCheck (POINTWISE + SUM, degree 3, lazy broadcast, h(1) omitted)\n";
}

void test_logup_gkr_batched_multi_column_and_poles() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    // Target table of size 32 with 2 columns: (k, k^2 + 5)
    std::vector<Fp> t_c0(32), t_c1(32), mult(32, Fp::zero());
    for (size_t j = 0; j < 32; ++j) {
        t_c0[j] = Fp::from_raw_unchecked(j);
        t_c1[j] = Fp::from_raw_unchecked(j * j + 5ULL);
    }

    // Two heterogeneous query segments:
    //   Segment 0: size 64 with private 0/1 mask mu0
    //   Segment 1: size 128 with public mask const 1
    std::vector<Fp> q0_c0(64), q0_c1(64), q0_mu(64);
    for (size_t i = 0; i < 64; ++i) {
        const size_t idx = (i * 7 + 3) % 32;
        q0_mu[i] = Fp::from_raw_unchecked(i % 3 == 0 ? 0ULL : 1ULL);
        q0_c0[i] = t_c0[idx];
        q0_c1[i] = t_c1[idx];
        if (!q0_mu[i].is_zero()) mult[idx] += Fp::one();
    }
    std::vector<Fp> q1_c0(128), q1_c1(128);
    for (size_t i = 0; i < 128; ++i) {
        const size_t idx = (i * 11 + 5) % 32;
        q1_c0[i] = t_c0[idx];
        q1_c1[i] = t_c1[idx];
        mult[idx] += Fp::one();
    }

    const std::vector<TableRegistration> regs = {
        TableRegistration::make("q0_c0", {64}),
        TableRegistration::make("q0_c1", {64}),
        TableRegistration::make("q0_mu", {64}),
        TableRegistration::make("q1_c0", {128}),
        TableRegistration::make("q1_c1", {128}),
        TableRegistration::make("mult", {32}),
    };
    const auto lay = JointMatrixLayout::build(0, false, regs, 256, 64, reg, true, 2048);
    const std::array<std::span<const Fp>, 6> spans = {q0_c0, q0_c1, q0_mu, q1_c0, q1_c1, mult};
    const auto tree = JointMasterTree::commit_fp(lay, make_seed(11), spans, false);

    LogUpQuerySpec qs0;
    qs0.label = "seg0";
    qs0.full_shape = {64};
    qs0.cols = {
        LookupAffineCol::from_priv(PcsColRef{"q0_c0", 0, 0, {64}, {}, false, false, false}),
        LookupAffineCol::from_priv(PcsColRef{"q0_c1", 0, 1, {64}, {}, false, false, false}),
    };
    qs0.mu_is_public = false;
    qs0.mu_priv = PcsColRef{"q0_mu", 0, 2, {64}, {}, false, false, false};

    LogUpQuerySpec qs1;
    qs1.label = "seg1";
    qs1.full_shape = {128};
    qs1.cols = {
        LookupAffineCol::from_priv(PcsColRef{"q1_c0", 0, 3, {128}, {}, false, false, false}),
        LookupAffineCol::from_priv(PcsColRef{"q1_c1", 0, 4, {128}, {}, false, false, false}),
    };
    qs1.mu_is_public = true;
    qs1.mu_pub = PublicCol::const_one({128});

    LogUpTableSpec tbl;
    tbl.label = "T_sq";
    tbl.full_shape = {32};
    tbl.cols = {
        LookupAffineCol::from_pub(PublicCol::explicit_fp("t0", {32}, t_c0)),
        LookupAffineCol::from_pub(PublicCol::explicit_fp("t1", {32}, t_c1)),
    };
    tbl.mult_is_public = false;
    tbl.mult_priv = PcsColRef{"mult", 0, 5, {32}, {}, false, false, false};

    const std::array<LogUpQuerySpec, 2> qspecs = {qs0, qs1};

    Transcript tr_p("M3_LOGUP_GKR");
    ProverPcsSession pcs_p(reg, make_seed(12), false);
    pcs_p.register_tree(&tree, &tr_p);
    const auto lu_prf = prove_logup_gkr("batched_2col", qspecs, tbl, pcs_p, tr_p);
    const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

    BinaryWriter bw;
    lu_prf.serialize(bw);
    const std::array<uint32_t, 2> qlogs = {6U, 7U};
    ARCHZKP_CHECK(bw.size() == LogUpGkrProof::exact_wire_bytes(qlogs, 5U));
    BinaryReader br(bw.data());
    const auto parsed = LogUpGkrProof::deserialize(br, qlogs, 5U);
    ARCHZKP_CHECK(br.eof());

    auto run_v = [&](const LogUpGkrProof& cand) {
        Transcript tr_v("M3_LOGUP_GKR");
        VerifierPcsSession pcs_v(reg);
        pcs_v.register_tree(tree.commitment(), &tr_v);
        verify_logup_gkr("batched_2col", qspecs, tbl, cand, pcs_v, tr_v);
        pcs_v.finalize_and_verify(pcs_prf, tr_v);
        return tr_v.state();
    };
    ARCHZKP_CHECK(run_v(parsed) == tr_p.state());

    // Tamper root_zero_gate, root_merge_gates, query_trees, table_tree -> ALL rejected!
    {
        auto bad = parsed;
        bad.root_zero_gate.end_values[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { run_v(bad); }));
    }
    {
        auto bad = parsed;
        bad.root_merge_gates[0].y_coeffs[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { run_v(bad); }));
    }
    {
        auto bad = parsed;
        bad.query_trees[1].layer_proofs[3].round_scalars[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { run_v(bad); }));
    }
    {
        auto bad = parsed;
        bad.table_tree.layer_proofs[2].hs += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { run_v(bad); }));
    }

    // Wrong multiplicity -> honest prover throws fractional sum mismatch!
    {
        auto bad_mult = mult;
        bad_mult[0] += Fp::one();
        const std::array<std::span<const Fp>, 6> bad_spans = {q0_c0, q0_c1, q0_mu, q1_c0, q1_c1, bad_mult};
        const auto bad_tree = JointMasterTree::commit_fp(lay, make_seed(11), bad_spans, false);
        Transcript tr_bad("M3_LOGUP_GKR");
        ProverPcsSession pcs_bad(reg, make_seed(12), false);
        pcs_bad.register_tree(&bad_tree, &tr_bad);
        ARCHZKP_CHECK(expect_throws([&]() { (void)prove_logup_gkr("batched_2col", qspecs, tbl, pcs_bad, tr_bad); }));
    }

    // Verify H-1(a) Fiat-Shamir root binding: even when register_tree(tree, nullptr) is called
    // without absorbing roots manually, changing any committed entry changes the LogUp root-bound
    // transcript state before squeezing gamma (making pre-commitment pole/gamma prediction impossible!).
    {
        const std::vector<TableRegistration> p_regs = {
            TableRegistration::make("q_ext", {4}),
            TableRegistration::make("t_ext", {4}),
            TableRegistration::make("m_ext", {4}),
        };
        const auto p_lay = JointMatrixLayout::build(0, true, p_regs, 64, 64, reg, true, 512);
        std::vector<ExtField> q_a(4, ExtField::one()), q_b(4, ExtField::one());
        q_b[0] = ExtField(Fp::from_raw_unchecked(7ULL));
        std::vector<ExtField> m_a(4, ExtField::one());
        const std::array<std::span<const ExtField>, 3> sp_a = {q_a, q_a, m_a};
        const std::array<std::span<const ExtField>, 3> sp_b = {q_b, q_b, m_a};
        const auto tree_a = JointMasterTree::commit_ext(p_lay, make_seed(31), sp_a, false);
        const auto tree_b = JointMasterTree::commit_ext(p_lay, make_seed(31), sp_b, false);
        ARCHZKP_CHECK(tree_a.root() != tree_b.root());

        LogUpQuerySpec pq;
        pq.label = "pole_q";
        pq.full_shape = {4};
        pq.cols = {LookupAffineCol::from_priv(PcsColRef{"q_ext", 0, 0, {4}, {}, false, true, false})};
        pq.mu_is_public = true;
        pq.mu_pub = PublicCol::const_one({4});

        LogUpTableSpec pt;
        pt.label = "pole_t";
        pt.full_shape = {4};
        pt.cols = {LookupAffineCol::from_priv(PcsColRef{"t_ext", 0, 1, {4}, {}, false, true, false})};
        pt.mult_is_public = false;
        pt.mult_priv = PcsColRef{"m_ext", 0, 2, {4}, {}, false, true, false};

        // Cross-check that proving on tree_a and verifying against tree_b (both with register_tree(..., nullptr))
        // MUST reject immediately because LogUp-GKR binds tree roots directly into the transcript!
        Transcript tr_a("ROOT_BIND_LU");
        ProverPcsSession pcs_a(reg, make_seed(32), false);
        pcs_a.register_tree(&tree_a, nullptr);
        const std::array<LogUpQuerySpec, 1> pq_arr = {pq};
        const auto prf_a = prove_logup_gkr("lu_rb", pq_arr, pt, pcs_a, tr_a);
        const auto pcs_prf_a = pcs_a.finalize_and_prove(tr_a);

        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_b("ROOT_BIND_LU");
            VerifierPcsSession pcs_b(reg);
            pcs_b.register_tree(tree_b.commitment(), nullptr);
            verify_logup_gkr("lu_rb", pq_arr, pt, prf_a, pcs_b, tr_b);
            pcs_b.finalize_and_verify(pcs_prf_a, tr_b);
        }));
    }

    std::cout << "  [OK] ZK-Masked LogUp-GKR (batched 2-col, private mu, root binding, nonzero-denom gates)\n";
}

void test_authfold_2axis_and_sumbridge() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    // Static weight tensor W[8, 4, 4] (128 Fp) in Static Tree 0;
    // Fold along BOTH tile axes (1, 2) in one single pass -> wb_tilde[8] (ExtField) in Online Tree 1!
    const std::vector<uint32_t> w_shape = {8, 4, 4};
    std::vector<Fp> W(128);
    for (size_t i = 0; i < 128; ++i) W[i] = Fp::from_raw_unchecked(3ULL + i * 29ULL);

    const std::vector<TableRegistration> stat_regs = {TableRegistration::make("W", w_shape)};
    const auto stat_lay = JointMatrixLayout::build(0, false, stat_regs, 128, 64, reg, false);
    const std::array<std::span<const Fp>, 1> stat_sp = {W};
    const auto stat_tree = JointMasterTree::commit_fp(stat_lay, make_seed(40), stat_sp, false);

    Transcript tr_alpha("AF_SB_ALPHA");
    const auto alpha_2axis = tr_alpha.squeeze_ext_vec("alpha_jk", 4);  // 2 bits for axis 1 + 2 bits for axis 2
    const auto wb_tilde = compute_auth_fold_fp(W, w_shape, std::array<uint32_t, 2>{1U, 2U}, alpha_2axis);
    ARCHZKP_CHECK(wb_tilde.size() == 8);

    // Also prepare two unequal-domain arrays for ZK_SumBridge: L1=16 vs L2=64 with identical sum!
    std::vector<ExtField> lhs_arr(16), rhs_arr(64);
    ExtField common_sum = ExtField::zero();
    for (size_t i = 0; i < 16; ++i) {
        lhs_arr[i] = ExtField(Fp::from_raw_unchecked(50 + i), Fp::from_raw_unchecked(i * 3 + 1), Fp::from_raw_unchecked(7));
        common_sum += lhs_arr[i];
    }
    ExtField partial = ExtField::zero();
    for (size_t i = 0; i < 63; ++i) {
        rhs_arr[i] = ExtField(Fp::from_raw_unchecked(10 + i), Fp::from_raw_unchecked(2 * i), Fp::from_raw_unchecked(1));
        partial += rhs_arr[i];
    }
    rhs_arr[63] = common_sum - partial;

    const std::vector<TableRegistration> onl_regs = {
        TableRegistration::make("wb_tilde", {8}),
        TableRegistration::make("sb_lhs", {16}),
        TableRegistration::make("sb_rhs", {64}),
    };
    const auto onl_lay = JointMatrixLayout::build(1, true, onl_regs, 128, 64, reg, true, 512);
    const std::array<std::span<const ExtField>, 3> onl_sp = {wb_tilde, lhs_arr, rhs_arr};
    const auto onl_tree = JointMasterTree::commit_ext(onl_lay, make_seed(41), onl_sp, false);

    PcsColRef w_ref{"W", 0, 0, w_shape, {}, false, false, false};
    PcsColRef wb_ref{"wb_tilde", 1, 0, {8}, {}, false, true, false};
    PcsColRef lhs_ref{"sb_lhs", 1, 1, {16}, {}, false, true, false};
    PcsColRef rhs_ref{"sb_rhs", 1, 2, {64}, {}, false, true, false};

    PointwisePolyCallback id_poly;
    id_poly.degree = 1U;
    id_poly.priv_degree = 1U;
    id_poly.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0]; };

    Transcript tr_p("M3_AF_SB");
    ProverPcsSession pcs_p(reg, make_seed(42), false);
    pcs_p.register_tree(&stat_tree, &tr_p);
    pcs_p.register_tree(&onl_tree, &tr_p);

    prove_auth_fold("W_2axis_fold", w_ref, wb_ref, w_shape, std::array<uint32_t, 2>{1U, 2U}, alpha_2axis, pcs_p, tr_p);
    const auto sb_prf = prove_sum_bridge("unequal_bridge", common_sum,
                                         std::array<uint32_t, 1>{16}, std::array<PcsColRef, 1>{lhs_ref}, {}, id_poly,
                                         std::array<uint32_t, 1>{64}, std::array<PcsColRef, 1>{rhs_ref}, {}, id_poly,
                                         pcs_p, tr_p);
    const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

    // Serialize & Verify SumBridge + 2-axis AuthFold
    BinaryWriter bw;
    sb_prf.serialize(bw);
    BinaryReader br(bw.data());
    const auto sb_parsed = SumBridgeProof::deserialize(br, 4U, 1U, 1U, 1U, 6U, 1U, 1U, 1U);
    ARCHZKP_CHECK(br.eof());

    auto run_v = [&](const SumBridgeProof& cand_sb) {
        Transcript tr_v("M3_AF_SB");
        VerifierPcsSession pcs_v(reg);
        pcs_v.register_tree(stat_tree.commitment(), &tr_v);
        pcs_v.register_tree(onl_tree.commitment(), &tr_v);
        verify_auth_fold("W_2axis_fold", w_ref, wb_ref, w_shape, std::array<uint32_t, 2>{1U, 2U}, alpha_2axis, pcs_v, tr_v);
        verify_sum_bridge("unequal_bridge",
                          std::array<uint32_t, 1>{16}, std::array<PcsColRef, 1>{lhs_ref}, {}, id_poly,
                          std::array<uint32_t, 1>{64}, std::array<PcsColRef, 1>{rhs_ref}, {}, id_poly,
                          cand_sb, pcs_v, tr_v);
        pcs_v.finalize_and_verify(pcs_prf, tr_v);
        return tr_v.state();
    };
    ARCHZKP_CHECK(run_v(sb_parsed) == tr_p.state());

    // Tamper s_bridge_shown -> rejected!
    {
        auto bad = sb_parsed;
        bad.s_bridge_shown += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { run_v(bad); }));
    }

    // Tamper 1 entry of wb_tilde -> cross-tree AuthFold MUST fail PCS verification!
    {
        auto bad_wb = wb_tilde;
        bad_wb[3] += ExtField::one();
        const std::array<std::span<const ExtField>, 3> bad_sp = {bad_wb, lhs_arr, rhs_arr};
        const auto bad_onl = JointMasterTree::commit_ext(onl_lay, make_seed(41), bad_sp, false);
        Transcript tr_bad("M3_AF_SB_BAD");
        ProverPcsSession pcs_bad(reg, make_seed(42), false);
        pcs_bad.register_tree(&stat_tree, &tr_bad);
        pcs_bad.register_tree(&bad_onl, &tr_bad);
        prove_auth_fold("W_2axis_fold", w_ref, wb_ref, w_shape, std::array<uint32_t, 2>{1U, 2U}, alpha_2axis, pcs_bad, tr_bad);
        // Prover's Row-Merge / base check catches the inconsistent cross-tree claim immediately!
        ARCHZKP_CHECK(expect_throws([&]() { (void)pcs_bad.finalize_and_prove(tr_bad); }));
    }

    std::cout << "  [OK] Single-Pass 2-Axis AuthFold (cross-tree, 0 wire bytes) & ZK_SumBridge\n";
}

void test_sat_round_shift12_boundaries_attacks_and_cuda_parity() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    // Exhaustive boundary test vector of length 64:
    std::vector<int64_t> accs = {
        0LL, 1LL, -1LL, 2047LL, 2048LL, 2049LL, -2048LL, -2049LL, -2050LL,
        INT24_MAX * 4096LL - 2048LL,
        INT24_MAX * 4096LL + 2047LL,   // exact INT24_MAX, d = 0, r = 4095
        INT24_MAX * 4096LL + 2048LL,   // INT24_MAX + 1 -> s = 0, d = 1, r = 0
        INT24_MAX * 4096LL + 4095LL,   // INT24_MAX + 1 -> s = 0, d = 1, r = 2047
        INT24_MIN * 4096LL - 2048LL,   // exact INT24_MIN, d = 0, r = 0
        INT24_MIN * 4096LL - 2049LL,   // INT24_MIN - 1 -> s = 1, d = 1, r = 4095
        INT24_MIN * 4096LL + 2047LL,   // exact INT24_MIN, d = 0, r = 4095
        (1LL << 58),                   // extreme positive saturation +2^58
        -(1LL << 58),                  // extreme negative saturation -2^58
        (1LL << 58) - 1LL,
        -(1LL << 58) + 1LL,
        (1LL << 58) - 2049LL,
        -(1LL << 58) + 2049LL,
    };
    while (accs.size() < 8192) {
        const int64_t k = static_cast<int64_t>(accs.size());
        accs.push_back(((k % 2 == 0) ? 1LL : -1LL) * (k * 123456789LL));
    }

    const auto wit = generate_sat_round_shift12_witness(accs);

    // Compute batched T_u16 multiplicities over all 8 range queries!
    std::vector<Fp> y_hi_x256(8192), r_x16(8192);
    for (size_t i = 0; i < 8192; ++i) {
        y_hi_x256[i] = wit.y_hi[i] * Fp::from_raw_unchecked(256ULL);
        r_x16[i] = wit.r[i] * Fp::from_raw_unchecked(16ULL);
    }
    const std::array<std::span<const Fp>, 8> u16_qvals = {
        wit.y_lo, wit.y_hi, y_hi_x256, wit.r, r_x16, wit.d0, wit.d1, wit.d2};
    const auto u16_mult = compute_u16_multiplicities(u16_qvals);

    const std::vector<TableRegistration> regs = {
        TableRegistration::make("acc", {8192}),
        TableRegistration::make("y_lo", {8192}),
        TableRegistration::make("y_hi", {8192}),
        TableRegistration::make("r", {8192}),
        TableRegistration::make("s", {8192}),
        TableRegistration::make("d0", {8192}),
        TableRegistration::make("d1", {8192}),
        TableRegistration::make("d2", {8192}),
        TableRegistration::make("m_u16", {T_U16_SIZE}),
    };
    const auto lay = JointMatrixLayout::build(0, false, regs, 8192, 64, reg, true, 4096);
    const std::array<std::span<const Fp>, 9> spans = {
        wit.acc_fp, wit.y_lo, wit.y_hi, wit.r, wit.s, wit.d0, wit.d1, wit.d2, u16_mult};

    SatRoundShift12Cols cols;
    cols.acc  = PcsColRef{"acc",  0, 0, {8192}, {}, false, false, false};
    cols.y_lo = PcsColRef{"y_lo", 0, 1, {8192}, {}, false, false, false};
    cols.y_hi = PcsColRef{"y_hi", 0, 2, {8192}, {}, false, false, false};
    cols.r    = PcsColRef{"r",    0, 3, {8192}, {}, false, false, false};
    cols.s    = PcsColRef{"s",    0, 4, {8192}, {}, false, false, false};
    cols.d0   = PcsColRef{"d0",   0, 5, {8192}, {}, false, false, false};
    cols.d1   = PcsColRef{"d1",   0, 6, {8192}, {}, false, false, false};
    cols.d2   = PcsColRef{"d2",   0, 7, {8192}, {}, false, false, false};
    const PcsColRef mult_col{"m_u16", 0, 8, {T_U16_SIZE}, {}, false, false, false};

    auto run_sat = [&](bool prefer_cuda) {
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(60), spans, prefer_cuda);
        Transcript tr("M3_SAT_SHIFT12");
        ProverPcsSession pcs(reg, make_seed(61), prefer_cuda);
        pcs.register_tree(&tree, &tr);
        const auto sat_prf = prove_sat_round_shift12("sat0", cols, mult_col, pcs, tr);
        const auto pcs_prf = pcs.finalize_and_prove(tr);
        BinaryWriter bw_sat, bw_pcs;
        sat_prf.serialize(bw_sat);
        pcs_prf.serialize(bw_pcs);
        return std::make_tuple(tree.commitment(), bw_sat.data(), bw_pcs.data(), tr.state());
    };

    const auto [comm_cpu, sat_bytes_cpu, pcs_bytes_cpu, state_cpu] = run_sat(false);

    // Verify CPU proof cleanly
    {
        BinaryReader br_sat(sat_bytes_cpu), br_pcs(pcs_bytes_cpu);
        const auto sat_p = SatRoundShift12Proof::deserialize(br_sat, 13U);
        const std::array<JointMatrixLayout, 1> lays = {lay};
        const auto pcs_p = BatSigmaPcsProof::deserialize(br_pcs, lays, reg);
        ARCHZKP_CHECK(br_sat.eof() && br_pcs.eof());

        Transcript tr_v("M3_SAT_SHIFT12");
        VerifierPcsSession pcs_v(reg);
        pcs_v.register_tree(comm_cpu, &tr_v);
        verify_sat_round_shift12("sat0", cols, mult_col, sat_p, pcs_v, tr_v);
        pcs_v.finalize_and_verify(pcs_p, tr_v);
        ARCHZKP_CHECK(tr_v.state() == state_cpu);

        // Tamper 1 scalar in SatRoundShift12Proof -> Verifier rejects!
        auto bad_sat = sat_p;
        bad_sat.zc_proof.round_scalars[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_b("M3_SAT_SHIFT12");
            VerifierPcsSession pcs_b(reg);
            pcs_b.register_tree(comm_cpu, &tr_b);
            verify_sat_round_shift12("sat0", cols, mult_col, bad_sat, pcs_b, tr_b);
            pcs_b.finalize_and_verify(pcs_p, tr_b);
        }));
    }

    // CPU == CUDA 100% Bit-Exact Parity on full SatRoundShift12 + T_u16 LogUp-GKR (65,536 rows -> hits CUDA GKR kernels!)
    if (is_cuda_available()) {
        const auto [comm_gpu, sat_bytes_gpu, pcs_bytes_gpu, state_gpu] = run_sat(true);
        ARCHZKP_CHECK(comm_cpu.root == comm_gpu.root);
        ARCHZKP_CHECK(sat_bytes_cpu == sat_bytes_gpu);
        ARCHZKP_CHECK(pcs_bytes_cpu == pcs_bytes_gpu);
        ARCHZKP_CHECK(state_cpu == state_gpu);
        std::cout << "  [OK] 6-Col Degree-3 SatRoundShift12 over T_u16 (all +-2^58/INT24 boundaries + 100% CPU == CUDA parity)\n";
    } else {
        std::cout << "  [OK] 6-Col Degree-3 SatRoundShift12 over T_u16 (all +-2^58/INT24 boundaries verified on CPU)\n";
    }

    // ADVERSARIAL ATTACK 1: Modular-Inverse Wrap Attack on y_hi = (P + 255) / 256!
    // Note: 256 * y_hi_evil == P + 255 == 255 (mod P) IS in T_u16, so without `y_hi in T_u16` this would forge!
    {
        const Fp y_hi_evil = Fp::from_raw_unchecked((GOLDILOCKS_P + 255ULL) / 256ULL);
        ARCHZKP_CHECK((y_hi_evil * Fp::from_raw_unchecked(256ULL)).v == 255ULL);  // Confirm attack premise!

        auto evil_y_hi = wit.y_hi;
        auto evil_acc = wit.acc_fp;
        evil_y_hi[0] = y_hi_evil;
        // Adjust acc[0] so C2 still holds identically mod P!
        const Fp y_evil = wit.y_lo[0] + y_hi_evil * Fp::from_raw_unchecked(1ULL << 16) -
                          Fp::from_raw_unchecked(1ULL << 23);
        evil_acc[0] = Fp::from_raw_unchecked(4096ULL) * y_evil + wit.r[0] - Fp::from_raw_unchecked(2048ULL);

        // Even if prover tries to satisfy C1..C4, LogUp-GKR against T_u16 MUST reject y_hi_evil!
        const std::array<std::span<const Fp>, 9> evil_spans = {
            evil_acc, wit.y_lo, evil_y_hi, wit.r, wit.s, wit.d0, wit.d1, wit.d2, u16_mult};
        const auto evil_tree = JointMasterTree::commit_fp(lay, make_seed(62), evil_spans, false);
        Transcript tr_e("M3_SAT_EVIL_WRAP");
        ProverPcsSession pcs_e(reg, make_seed(63), false);
        pcs_e.register_tree(&evil_tree, &tr_e);
        ARCHZKP_CHECK(expect_throws([&]() { (void)prove_sat_round_shift12("sat_evil", cols, mult_col, pcs_e, tr_e); }));
    }

    // ADVERSARIAL ATTACK 2: Fake saturation (d = 1 when y != INT24_MAX, violating C3!)
    {
        auto bad_d0 = wit.d0;
        auto bad_acc = wit.acc_fp;
        bad_d0[0] = Fp::one();
        // Keep C2 satisfied while y[0] == 0 != INT24_MAX -> C3 = (1-0)*1*(INT24_MAX - 0) != 0!
        bad_acc[0] += Fp::from_raw_unchecked(4096ULL);
        const std::array<std::span<const Fp>, 9> bad_spans = {
            bad_acc, wit.y_lo, wit.y_hi, wit.r, wit.s, bad_d0, wit.d1, wit.d2, u16_mult};
        const auto bad_tree = JointMasterTree::commit_fp(lay, make_seed(64), bad_spans, false);
        Transcript tr_e("M3_SAT_EVIL_C3");
        ProverPcsSession pcs_e(reg, make_seed(65), false);
        pcs_e.register_tree(&bad_tree, &tr_e);
        ARCHZKP_CHECK(expect_throws([&]() { (void)prove_sat_round_shift12("sat_c3", cols, mult_col, pcs_e, tr_e); }));
    }

    // ADVERSARIAL ATTACK 3: Out-of-range remainder r = 4096 (in T_u16, but 16*r = 65536 NOT in T_u16!)
    {
        auto bad_r = wit.r;
        auto bad_acc = wit.acc_fp;
        bad_r[0] = Fp::from_raw_unchecked(4096ULL);
        bad_acc[0] += Fp::from_raw_unchecked(4096ULL);
        const std::array<std::span<const Fp>, 9> bad_spans = {
            bad_acc, wit.y_lo, wit.y_hi, bad_r, wit.s, wit.d0, wit.d1, wit.d2, u16_mult};
        const auto bad_tree = JointMasterTree::commit_fp(lay, make_seed(66), bad_spans, false);
        Transcript tr_e("M3_SAT_EVIL_R");
        ProverPcsSession pcs_e(reg, make_seed(67), false);
        pcs_e.register_tree(&bad_tree, &tr_e);
        ARCHZKP_CHECK(expect_throws([&]() { (void)prove_sat_round_shift12("sat_r", cols, mult_col, pcs_e, tr_e); }));
    }

    std::cout << "  [OK] SatRoundShift12 adversarial attacks rejected (mod-P wrap y_hi=(P+255)/256, fake d, r=4096)\n";
}

void test_audit_regressions_m3() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);

    // 1. C-2 Regression: Correlated EQ_EVAL / SUM start_form_opt forgery MUST be rejected!
    {
        const std::vector<uint32_t> shp = {16};
        std::vector<Fp> col_a(16), col_b(16);
        for (size_t i = 0; i < 16; ++i) {
            col_a[i] = Fp::from_raw_unchecked(i + 1ULL);
            col_b[i] = Fp::from_raw_unchecked(2ULL * i + 3ULL);
        }
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("a", {16}),
            TableRegistration::make("b", {16}),
        };
        const auto lay = JointMatrixLayout::build(0, false, regs, 64, 64, reg, true, 512);
        const std::array<std::span<const Fp>, 2> sp = {col_a, col_b};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(140), sp, false);

        const PcsColRef ref_a{"a", 0, 0, {16}, {}, false, false, false};
        const PcsColRef ref_b{"b", 0, 1, {16}, {}, false, false, false};
        PointwisePolyCallback id_cb;
        id_cb.degree = 1U;
        id_cb.priv_degree = 1U;
        id_cb.eval_fp = [](const Fp* p, const Fp*) -> Fp { return p[0]; };
        id_cb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0]; };

        Transcript tr_t("C2_TAU");
        const auto tau0 = tr_t.squeeze_ext_vec("t0", 4);
        const auto tau1 = tr_t.squeeze_ext_vec("t1", 4);
        const ExtField s0_true = tree.eval_table_mle(0, tau0);
        const ExtField s1_true = tree.eval_table_mle(1, tau1);

        LinearForm f0_true, f1_true;
        f0_true.add_const(s0_true);
        f1_true.add_const(s1_true);

        Transcript tr_p("C2_REPRO");
        ProverPcsSession pcs_p(reg, make_seed(141), false);
        pcs_p.register_tree(&tree, &tr_p);
        auto [zp0, o0] = prove_gruen_zerocheck(
            "c2_0", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_a}, {}, id_cb, pcs_p, tr_p, &f0_true, tau0);
        auto [zp1, o1] = prove_gruen_zerocheck(
            "c2_1", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_b}, {}, id_cb, pcs_p, tr_p, &f1_true, tau1);
        const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

        // Honest verify succeeds
        {
            Transcript tr_v("C2_REPRO");
            VerifierPcsSession pcs_v(reg);
            pcs_v.register_tree(tree.commitment(), &tr_v);
            verify_gruen_zerocheck("c2_0", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_a}, {}, id_cb,
                                   zp0, pcs_v, tr_v, &f0_true, tau0);
            verify_gruen_zerocheck("c2_1", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_b}, {}, id_cb,
                                   zp1, pcs_v, tr_v, &f1_true, tau1);
            pcs_v.finalize_and_verify(pcs_prf, tr_v);
        }

        // Replaying honest (zp0, zp1) against ANY shifted targets (even correlated!) MUST fail!
        const ExtField d0(Fp::from_raw_unchecked(777ULL));
        LinearForm f0_bad, f1_bad;
        f0_bad.add_const(s0_true + d0);
        f1_bad.add_const(s1_true - d0);
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_v("C2_REPRO");
            VerifierPcsSession pcs_v(reg);
            pcs_v.register_tree(tree.commitment(), &tr_v);
            verify_gruen_zerocheck("c2_0", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_a}, {}, id_cb,
                                   zp0, pcs_v, tr_v, &f0_bad, tau0);
            verify_gruen_zerocheck("c2_1", ZeroCheckMode::EQ_EVAL, shp, std::array<PcsColRef, 1>{ref_b}, {}, id_cb,
                                   zp1, pcs_v, tr_v, &f1_bad, tau1);
            pcs_v.finalize_and_verify(pcs_prf, tr_v);
        }));
    }

    // 2. H-1(a) & H-1(b) Regressions:
    //    (a) Even with default register_tree(comm) (tr = nullptr), LogUp-GKR binds tree roots pre-gamma!
    //    (b) Pre-beta-pinned degree-3 nonzero gate (z_nz = B_Q * B_T * mask[s_rm] != 0) rejects zero z_nz,
    //        tampering, AND adaptive post-beta forgery attacks (Exploit 3B) 100%!
    {
        std::vector<Fp> qv(8), tv(4), mv(4, Fp::zero());
        for (size_t j = 0; j < 4; ++j) tv[j] = Fp::from_raw_unchecked(j);
        for (size_t i = 0; i < 8; ++i) {
            qv[i] = tv[i % 4];
            mv[i % 4] += Fp::one();
        }
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("q", {8}),
            TableRegistration::make("t", {4}),
            TableRegistration::make("m", {4}),
        };
        const auto lay = JointMatrixLayout::build(0, false, regs, 64, 64, reg, true, 512);
        const std::array<std::span<const Fp>, 3> sp = {qv, tv, mv};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(150), sp, false);

        LogUpQuerySpec qs;
        qs.label = "q0";
        qs.full_shape = {8};
        qs.cols = {LookupAffineCol::from_priv(PcsColRef{"q", 0, 0, {8}, {}, false, false, false})};
        qs.mu_is_public = true;
        qs.mu_pub = PublicCol::const_one({8});

        LogUpTableSpec ts;
        ts.label = "t0";
        ts.full_shape = {4};
        ts.cols = {LookupAffineCol::from_priv(PcsColRef{"t", 0, 1, {4}, {}, false, false, false})};
        ts.mult_is_public = false;
        ts.mult_priv = PcsColRef{"m", 0, 2, {4}, {}, false, false, false};

        // Register WITHOUT passing &tr (default nullptr) — H-1(a) must still bind roots!
        Transcript tr_p("H1_REPRO");
        ProverPcsSession pcs_p(reg, make_seed(151), false);
        pcs_p.register_tree(&tree);  // tr == nullptr intentionally!
        const auto lu_prf = prove_logup_gkr("lu_h1", std::array<LogUpQuerySpec, 1>{qs}, ts, pcs_p, tr_p);
        const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

        // Verify exact wire bytes include z_nz (24B) + root_nonzero_gate (168B) = +192B
        BinaryWriter bw;
        lu_prf.serialize(bw);
        const std::array<uint32_t, 1> ql = {3U};
        ARCHZKP_CHECK(bw.size() == LogUpGkrProof::exact_wire_bytes(ql, 2U));
        BinaryReader br(bw.data());
        const auto lu_rt = LogUpGkrProof::deserialize(br, ql, 2U);
        ARCHZKP_CHECK(br.remaining() == 0);
        ARCHZKP_CHECK(lu_rt.z_nz == lu_prf.z_nz && !lu_rt.z_nz.is_zero());

        auto run_v = [&](const LogUpGkrProof& cand_lu, const MasterTreeCommitment& comm_use) {
            Transcript tr_v("H1_REPRO");
            VerifierPcsSession pcs_v(reg);
            pcs_v.register_tree(comm_use);  // tr == nullptr intentionally!
            verify_logup_gkr("lu_h1", std::array<LogUpQuerySpec, 1>{qs}, ts, cand_lu, pcs_v, tr_v);
            pcs_v.finalize_and_verify(pcs_prf, tr_v);
        };
        run_v(lu_rt, tree.commitment());

        // Tamper z_nz == 0, z_nz += 1, and root_nonzero_gate.end_values[0..2] -> MUST fail!
        {
            auto bad = lu_prf;
            bad.z_nz = ExtField::zero();
            ARCHZKP_CHECK(expect_throws([&]() { run_v(bad, tree.commitment()); }));
        }
        {
            auto bad = lu_prf;
            bad.z_nz += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_v(bad, tree.commitment()); }));
        }
        for (size_t c = 0; c < 3; ++c) {
            auto bad = lu_prf;
            bad.root_nonzero_gate.end_values[c] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_v(bad, tree.commitment()); }));
        }
        // Exploit 3A check: altering 1 entry of committed tree changes root -> changes gamma even with tr=nullptr!
        {
            auto bad_qv = qv;
            bad_qv[0] = Fp::from_raw_unchecked(999999ULL);
            const std::array<std::span<const Fp>, 3> bad_sp = {bad_qv, tv, mv};
            const auto bad_tree = JointMasterTree::commit_fp(lay, make_seed(150), bad_sp, false);
            ARCHZKP_CHECK(expect_throws([&]() { run_v(lu_prf, bad_tree.commitment()); }));
        }
        // Exploit 3B adaptive post-beta forgery check:
        // Commit B_Q == 0 and B_T == 7 in PCS, then run BOTH:
        //   (A) Adaptive post-beta vhat[2] = z_nz / (vhat[0]*vhat[1]) (satisfies claim0, violates link_rm!)
        //   (B) Honest vhat[0..2] with forged pre-beta y_coeffs (satisfies link_bq/bt/rm, violates claim0!)
        // Both MUST be rejected by verify_gruen_zerocheck + link claims + VerifierPcsSession::finalize_and_verify!
        {
            const std::vector<Fp> bq_tbl = {Fp::zero()};
            const std::vector<Fp> bt_tbl = {Fp::from_raw_unchecked(7ULL)};
            const std::vector<TableRegistration> nz_regs = {
                TableRegistration::make("bq0", {1}),
                TableRegistration::make("bt7", {1}),
            };
            const auto nz_lay = JointMatrixLayout::build(0, false, nz_regs, 64, 64, reg, true, 128);
            const std::array<std::span<const Fp>, 2> nz_sp = {bq_tbl, bt_tbl};
            const auto nz_tree = JointMasterTree::commit_fp(nz_lay, make_seed(152), nz_sp, false);

            const ExtField z_fake(Fp::from_raw_unchecked(42ULL));
            std::array<PcsColRef, 3> nz_vcols;
            for (int c = 0; c < 3; ++c) {
                nz_vcols[c].label = "lu_nz" + std::to_string(c);
                nz_vcols[c].full_shape = {};
                nz_vcols[c].is_ext = true;
                nz_vcols[c].is_virtual = true;
            }
            PointwisePolyCallback nz_cb;
            nz_cb.degree = 3U;
            nz_cb.priv_degree = 3U;
            nz_cb.eval_ext = [z_fake](const ExtField* v, const ExtField*) -> ExtField {
                return v[0] * v[1] * v[2] - z_fake;
            };

            auto run_post_beta_attack = [&](bool adaptive_vhat2) {
                // Step 1: Forge ZeroCheckProof adaptively using full knowledge of committed mask bank
                Transcript tr_atk("EXPLOIT_3B_ADAPTIVE");
                ProverPcsSession pcs_atk(reg, make_seed(153), false);
                pcs_atk.register_tree(&nz_tree, &tr_atk);
                const uint32_t s_rm = pcs_atk.alloc_mask_slots(1);
                const ExtField r_m = pcs_atk.get_mask_value(s_rm);
                tr_atk.absorb_ext("lu_3b/root_nz/z", z_fake);

                // Mirror verify_gruen_zerocheck transcript up to beta
                const std::string sid_nz = "lu_3b/root_nz";
                tr_atk.absorb_bytes("zc/stmt",
                                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid_nz.data()), sid_nz.size()));
                tr_atk.absorb_u64("zc/mode", static_cast<uint64_t>(ZeroCheckMode::EQ_EVAL));
                tr_atk.absorb_u64("zc/ell", 0ULL);
                tr_atk.absorb_u64("zc/deg", 3ULL);
                tr_atk.absorb_u64("zc/pdeg", 3ULL);
                tr_atk.absorb_u64("zc/npriv", 3ULL);
                for (size_t i = 0; i < 3; ++i) nz_vcols[i].absorb_into(tr_atk, "zc/p" + std::to_string(i));
                tr_atk.absorb_u64("zc/npub", 0ULL);
                tr_atk.absorb_u64("zc/comm/nroots", 1ULL);
                tr_atk.absorb_u64("zc/comm/rt_id_0", 0ULL);
                tr_atk.absorb_digest("zc/comm/rt_0", nz_tree.root());
                tr_atk.absorb_u64("zc/has_start", 0ULL);
                tr_atk.absorb_ext_vec("zc/tau_given", {});

                const uint32_t u_base = pcs_atk.alloc_mask_slots(4);
                const uint32_t end_base = pcs_atk.alloc_mask_slots(3);
                const ExtField u0 = pcs_atk.get_mask_value(u_base);
                const ExtField u1 = pcs_atk.get_mask_value(u_base + 1U);
                const ExtField u2 = pcs_atk.get_mask_value(u_base + 2U);
                const ExtField u3 = pcs_atk.get_mask_value(u_base + 3U);
                const ExtField d0 = pcs_atk.get_mask_value(end_base);
                const ExtField d1 = pcs_atk.get_mask_value(end_base + 1U);
                const ExtField d2 = pcs_atk.get_mask_value(end_base + 2U);

                ZeroCheckProof forged;
                forged.mode = ZeroCheckMode::EQ_EVAL;
                forged.num_vars = 0U;
                forged.degree = 3U;
                forged.priv_degree = 3U;
                forged.num_end_values = 3U;
                forged.hs = u0;
                tr_atk.absorb_ext("zc/hs", forged.hs);
                const ExtField eps = tr_atk.squeeze_ext("zc/eps");

                if (adaptive_vhat2) {
                    // Attempt A: set y_coeffs = (u1, u2, u3) so cur == U(beta), then pick vhat[2] AFTER beta!
                    forged.y_coeffs = {u1, u2, u3};
                } else {
                    // Attempt B: cancel beta^1..beta^3 of (0+Y*d0)*(7+Y*d1)*(r_m+Y*d2)
                    const ExtField bt7(Fp::from_raw_unchecked(7ULL));
                    const ExtField c1 = d0 * bt7 * r_m;
                    const ExtField c2 = d0 * (bt7 * d2 + d1 * r_m);
                    const ExtField c3 = d0 * d1 * d2;
                    forged.y_coeffs = {u1 + eps * c1, u2 + eps * c2, u3 + eps * c3};
                }
                for (uint32_t k = 1U; k <= 3U; ++k) {
                    tr_atk.absorb_ext("zc/yq" + std::to_string(k), forged.y_coeffs[k - 1U]);
                }
                const ExtField beta = tr_atk.squeeze_ext("zc/beta");
                const ExtField vhat0 = beta * d0;  // B_Q = 0
                const ExtField vhat1 = ExtField(Fp::from_raw_unchecked(7ULL)) + beta * d1;  // B_T = 7
                const ExtField vhat2 = adaptive_vhat2
                    ? (z_fake * (vhat0 * vhat1).inv())  // Adaptive post-beta forgery!
                    : (r_m + beta * d2);                // Honest mask link, nonzero constant residual!
                forged.end_values = {vhat0, vhat1, vhat2};
                for (size_t c = 0; c < 3; ++c) tr_atk.absorb_ext("zc/vhat" + std::to_string(c), forged.end_values[c]);

                // Record the exact same 4 claims (claim0 + 3 pre-beta links) on ProverPcsSession
                ExtField cur = forged.hs + forged.y_coeffs[0] * beta +
                               forged.y_coeffs[1] * (beta * beta) +
                               forged.y_coeffs[2] * (beta * beta * beta);
                const ExtField s0 = nz_cb.eval_ext(forged.end_values.data(), nullptr);
                LinearForm cl0;
                cl0.add_mask(u_base, ExtField::one());
                cl0.add_mask(u_base + 1U, beta);
                cl0.add_mask(u_base + 2U, beta * beta);
                cl0.add_mask(u_base + 3U, beta * beta * beta);
                cl0.add_const(eps * s0 - cur);
                pcs_atk.add_claim(std::move(cl0));

                LinearForm lk_bq;
                lk_bq.add_hidden(HiddenScalarRef{end_base, vhat0, beta}, ExtField::one());
                lk_bq.add_table_eval(0, 0, {}, -ExtField::one());
                pcs_atk.add_claim(std::move(lk_bq));

                LinearForm lk_bt;
                lk_bt.add_hidden(HiddenScalarRef{end_base + 1U, vhat1, beta}, ExtField::one());
                lk_bt.add_table_eval(0, 1, {}, -ExtField::one());
                pcs_atk.add_claim(std::move(lk_bt));

                LinearForm lk_rm;
                lk_rm.add_hidden(HiddenScalarRef{end_base + 2U, vhat2, beta}, ExtField::one());
                lk_rm.add_mask(s_rm, -ExtField::one());
                pcs_atk.add_claim(std::move(lk_rm));

                const auto forged_pcs = pcs_atk.finalize_and_prove(tr_atk);

                // Step 2: Run unmodified Verifier — MUST throw!
                Transcript tr_v("EXPLOIT_3B_ADAPTIVE");
                VerifierPcsSession pcs_v(reg);
                pcs_v.register_tree(nz_tree.commitment(), &tr_v);
                const uint32_t s_rm_v = pcs_v.alloc_mask_slots(1);
                tr_v.absorb_ext("lu_3b/root_nz/z", z_fake);
                const auto nz_out = verify_gruen_zerocheck(
                    "lu_3b/root_nz", ZeroCheckMode::EQ_EVAL, {}, nz_vcols, {}, nz_cb, forged, pcs_v, tr_v, nullptr, {});
                LinearForm v_bq;
                v_bq.add_hidden(nz_out.end_refs[0], ExtField::one());
                v_bq.add_table_eval(0, 0, {}, -ExtField::one());
                pcs_v.add_claim(std::move(v_bq));
                LinearForm v_bt;
                v_bt.add_hidden(nz_out.end_refs[1], ExtField::one());
                v_bt.add_table_eval(0, 1, {}, -ExtField::one());
                pcs_v.add_claim(std::move(v_bt));
                LinearForm v_rm;
                v_rm.add_hidden(nz_out.end_refs[2], ExtField::one());
                v_rm.add_mask(s_rm_v, -ExtField::one());
                pcs_v.add_claim(std::move(v_rm));
                pcs_v.finalize_and_verify(forged_pcs, tr_v);
            };
            ARCHZKP_CHECK(expect_throws([&]() { run_post_beta_attack(true); }));
            ARCHZKP_CHECK(expect_throws([&]() { run_post_beta_attack(false); }));
        }

        // L-4 Regression: prove_logup_gkr & verify_logup_gkr MUST reject is_virtual=true private refs!
        {
            auto check_virt_rejected = [&](const LogUpQuerySpec& bad_qs, const LogUpTableSpec& bad_ts) {
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript t1("L4_P");
                    ProverPcsSession p1(reg, make_seed(154), false);
                    p1.register_tree(&tree, &t1);
                    (void)prove_logup_gkr("l4_p", std::array<LogUpQuerySpec, 1>{bad_qs}, bad_ts, p1, t1);
                }));
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript t2("L4_V");
                    VerifierPcsSession v1(reg);
                    v1.register_tree(tree.commitment(), &t2);
                    verify_logup_gkr("l4_v", std::array<LogUpQuerySpec, 1>{bad_qs}, bad_ts, lu_prf, v1, t2);
                }));
            };
            {
                auto bq = qs;
                bq.cols[0].priv_col.is_virtual = true;
                check_virt_rejected(bq, ts);
            }
            {
                auto bq = qs;
                bq.mu_is_public = false;
                bq.mu_priv = PcsColRef{"q", 0, 0, {8}, {}, false, false, true};
                check_virt_rejected(bq, ts);
            }
            {
                auto bt = ts;
                bt.cols[0].priv_col.is_virtual = true;
                check_virt_rejected(qs, bt);
            }
            {
                auto bt = ts;
                bt.mult_priv.is_virtual = true;
                check_virt_rejected(qs, bt);
            }
        }
    }

    // 3. M-1 Regression: start_form_opt->bilinear_terms MUST be evaluated & enforced (never dropped)!
    {
        const std::vector<uint32_t> shp = {16};
        std::vector<Fp> ones(16, Fp::one());
        const std::vector<TableRegistration> regs = {TableRegistration::make("ones", {16})};
        const auto lay = JointMatrixLayout::build(0, false, regs, 64, 64, reg, true, 512);
        const std::array<std::span<const Fp>, 1> sp = {ones};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(160), sp, false);

        const PcsColRef ref_o{"ones", 0, 0, {16}, {}, false, false, false};
        PointwisePolyCallback id_cb;
        id_cb.degree = 1U;
        id_cb.priv_degree = 1U;
        id_cb.eval_fp = [](const Fp* p, const Fp*) -> Fp { return p[0]; };
        id_cb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0]; };

        // Bilinear term q_row=[1], q_col=[1..1 (16 ones), 0..0] evaluates to 16!
        std::vector<ExtField> q_row = {ExtField::one()};
        std::vector<ExtField> q_col(64, ExtField::zero());
        for (size_t i = 0; i < 16; ++i) q_col[i] = ExtField::one();

        // Honest: sum(ones) == 16 == 0 + bilinear(ones) -> PASSES!
        LinearForm good_sf;
        good_sf.add_bilinear(0, q_row, q_col, ExtField::one());
        {
            Transcript tr_p("M1_BILIN_OK");
            ProverPcsSession pcs_p(reg, make_seed(161), false);
            pcs_p.register_tree(&tree, &tr_p);
            auto [zp, zout] = prove_gruen_zerocheck(
                "m1_ok", ZeroCheckMode::SUM, shp, std::array<PcsColRef, 1>{ref_o}, {}, id_cb, pcs_p, tr_p, &good_sf);
            const auto pcs_prf = pcs_p.finalize_and_prove(tr_p);

            Transcript tr_v("M1_BILIN_OK");
            VerifierPcsSession pcs_v(reg);
            pcs_v.register_tree(tree.commitment(), &tr_v);
            verify_gruen_zerocheck(
                "m1_ok", ZeroCheckMode::SUM, shp, std::array<PcsColRef, 1>{ref_o}, {}, id_cb, zp, pcs_v, tr_v, &good_sf);
            pcs_v.finalize_and_verify(pcs_prf, tr_v);
        }

        // Exploit 5 check: sum(ones)=16 vs 16 + bilinear(ones)=32 MUST FAIL!
        LinearForm evil_sf;
        evil_sf.add_const(ExtField(Fp::from_raw_unchecked(16ULL)));
        evil_sf.add_bilinear(0, q_row, q_col, ExtField::one());
        {
            Transcript tr_e("M1_BILIN_EVIL");
            ProverPcsSession pcs_e(reg, make_seed(162), false);
            pcs_e.register_tree(&tree, &tr_e);
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_gruen_zerocheck(
                    "m1_bad", ZeroCheckMode::SUM, shp, std::array<PcsColRef, 1>{ref_o}, {}, id_cb, pcs_e, tr_e, &evil_sf);
                (void)pcs_e.finalize_and_prove(tr_e);
            }));
        }
    }

    // 4. L-2 Regression: prove_auth_fold rejects virtual or broadcast PcsColRef!
    {
        const std::vector<TableRegistration> regs = {TableRegistration::make("s", {16})};
        const auto lay = JointMatrixLayout::build(0, false, regs, 64, 64, reg, true, 128);
        std::vector<Fp> dat(16, Fp::one());
        const std::array<std::span<const Fp>, 1> sp = {dat};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(170), sp, false);
        Transcript tr_l2("L2_AF");
        ProverPcsSession pcs_l2(reg, make_seed(171), false);
        pcs_l2.register_tree(&tree, &tr_l2);
        PcsColRef virt_col{"v", 0, 0, {4, 4}, {}, false, false, true};
        PcsColRef norm_col{"s", 0, 0, {4}, {}, false, false, false};
        const std::array<uint32_t, 2> fshp = {4, 4};
        const std::array<uint32_t, 1> fax = {1};
        const std::array<ExtField, 2> alf = {ExtField::one(), ExtField::one()};
        ARCHZKP_CHECK(expect_throws([&]() {
            prove_auth_fold("af_virt", virt_col, norm_col, fshp, fax, alf, pcs_l2, tr_l2);
        }));
    }

    // 5. 8B-Tier GKR Layer k = 32 (2^33 domain, M4-H3) Regression:
    //    Verify LogUp-GKR verifier executes layer k = 32 cleanly (0 UBSan 1U<<32 shift UB, 0 header mismatch)!
    {
        const std::vector<uint32_t> ql_8b = {33U};
        const uint32_t tl_8b = 16U;
        const size_t nbytes = LogUpGkrProof::exact_wire_bytes(ql_8b, tl_8b);
        std::vector<uint8_t> raw(nbytes, 0);
        // Set z_nz = 1 (offset = 168B after root_zero_gate) so verifier passes z_nz != 0 and runs all 33 GKR layers!
        raw[168] = 1U;
        BinaryReader br(raw);
        const auto lu_8b = LogUpGkrProof::deserialize(br, ql_8b, tl_8b);
        ARCHZKP_CHECK(br.remaining() == 0);
        ARCHZKP_CHECK(lu_8b.query_trees[0].layer_proofs.back().num_vars == 32U);

        // Minimal mock commitment with enough mask slots for 33-var + 16-var GKR trees (~1800 slots)
        const std::vector<TableRegistration> regs_8b = {TableRegistration::make("dummy", {16})};
        const auto lay_8b = JointMatrixLayout::build(0, false, regs_8b, 64, 64, reg, true, 4096);
        MasterTreeCommitment comm_8b;
        comm_8b.layout = lay_8b;

        LogUpQuerySpec qs_8b;
        qs_8b.label = "w_8b";
        qs_8b.full_shape = {524288U, 128U, 128U};  // 2^33 elements (exact 8B ST_W shape!)
        qs_8b.cols = {LookupAffineCol::from_pub(PublicCol::const_one({524288U, 128U, 128U}))};
        qs_8b.mu_is_public = true;
        qs_8b.mu_pub = PublicCol::const_one({524288U, 128U, 128U});

        LogUpTableSpec ts_8b;
        ts_8b.label = "t_u16";
        ts_8b.full_shape = {65536U};
        ts_8b.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        ts_8b.mult_is_public = true;
        ts_8b.mult_pub = PublicCol::const_one({65536U});

        Transcript tr_8b("GKR_8B_K32");
        VerifierPcsSession pcs_8b(reg);
        pcs_8b.register_tree(comm_8b, &tr_8b);
        // Must traverse ALL layers k = 0..32 without throwing or triggering UBSan!
        verify_logup_gkr("lu_8b_k32", std::array<LogUpQuerySpec, 1>{qs_8b}, ts_8b, lu_8b, pcs_8b, tr_8b);
        ARCHZKP_CHECK(pcs_8b.num_claims() > 33);
    }

    // 6. R4 M-1 Regression: 8B T=262,144 ZC[18] shape {2048, 131072, 262144, 128} (num_vars = 53 <= 56):
    //    Verify product_shape allows up to 2^56 (matching ZeroCheckProof::deserialize's num_vars <= 56)
    //    and verify_gruen_zerocheck walks all 53 rounds cleanly without throwing or triggering UBSan!
    {
        const std::vector<uint32_t> shp_53 = {2048U, 131072U, 262144U, 128U};  // 2^11 * 2^17 * 2^18 * 2^7 = 2^53
        constexpr uint32_t kEll = 53U;
        constexpr uint32_t kDeg = 3U;
        constexpr uint32_t kPrivDeg = 3U;
        constexpr uint32_t kNumEnd = 2U;

        ZeroCheckProof zp_53;
        zp_53.mode = ZeroCheckMode::POINTWISE;
        zp_53.num_vars = kEll;
        zp_53.degree = kDeg;
        zp_53.priv_degree = kPrivDeg;
        zp_53.num_end_values = kNumEnd;
        zp_53.hs = ExtField::one();
        zp_53.round_scalars.assign(static_cast<size_t>(kEll) * kDeg, ExtField::one());
        zp_53.y_coeffs.assign(kPrivDeg, ExtField::one());
        zp_53.end_values.assign(kNumEnd, ExtField::one());

        BinaryWriter bw;
        zp_53.serialize(bw);
        BinaryReader br(bw.data());
        const auto zp_rt = ZeroCheckProof::deserialize(br, ZeroCheckMode::POINTWISE, kEll, kDeg, kPrivDeg, kNumEnd);
        ARCHZKP_CHECK(br.remaining() == 0);
        ARCHZKP_CHECK(zp_rt.num_vars == kEll);

        const std::vector<TableRegistration> regs_53 = {
            TableRegistration::make("q_b_d", {2048U, 128U}),
            TableRegistration::make("s_single", {16U}),
        };
        const auto lay_53 = JointMatrixLayout::build(0, false, regs_53, 64, 64, reg, true, 4096);
        MasterTreeCommitment comm_53;
        comm_53.layout = lay_53;

        const std::array<PcsColRef, 2> priv_53 = {{
            PcsColRef{"q_b_d", 0, 0, shp_53, {0U, 3U}, false, false, false},
            PcsColRef{"s_single", 0, 1, shp_53, {}, true, false, false},
        }};
        const std::array<PublicCol, 1> pub_53 = {{
            PublicCol::const_one(shp_53, "one_53"),
        }};
        PointwisePolyCallback cb_53;
        cb_53.degree = kDeg;
        cb_53.priv_degree = kPrivDeg;
        cb_53.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField {
            return p[0] * p[0] * p[1] - b[0];
        };

        Transcript tr_53("ZC18_8B_53VARS");
        VerifierPcsSession pcs_53(reg);
        pcs_53.register_tree(comm_53, &tr_53);
        const auto zout_53 = verify_gruen_zerocheck(
            "zc18_8b_t262k", ZeroCheckMode::POINTWISE, shp_53, priv_53, pub_53, cb_53, zp_rt, pcs_53, tr_53);
        ARCHZKP_CHECK(zout_53.endpoint.size() == kEll);
        ARCHZKP_CHECK(zout_53.end_refs.size() == kNumEnd);
        ARCHZKP_CHECK(pcs_53.num_claims() == 3);

        // Shapes exceeding 2^56 must still be rejected cleanly!
        const std::vector<uint32_t> shp_57 = {32768U, 131072U, 262144U, 128U};  // 2^57 > 2^56
        ARCHZKP_CHECK(expect_throws([&]() {
            PcsColRef too_big{"x", 0, 0, shp_57, {}, true, false, false};
            (void)too_big.domain_size();
        }));
    }

    std::cout << "  [OK] M3 audit regressions passed (C-2, H-1a/b post-beta, M-1, L-2, L-4, 8B k=32 & 53-var ZC[18] all closed)\n"
              << std::flush;
}

void test_round1_iop_audit_regressions() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);

    // 1. [HIGH] Standalone prove_sat_round_shift12 & verify_sat_round_shift12 Non-Virtual & Shape Guard:
    {
        std::vector<int64_t> accs(16, 0LL);
        for (size_t i = 0; i < 16; ++i) accs[i] = static_cast<int64_t>(i) * 4096LL - 16384LL;
        const auto wit = generate_sat_round_shift12_witness(accs);

        std::vector<Fp> y_hi_x256(16), r_x16(16);
        for (size_t i = 0; i < 16; ++i) {
            y_hi_x256[i] = wit.y_hi[i] * Fp::from_raw_unchecked(256ULL);
            r_x16[i] = wit.r[i] * Fp::from_raw_unchecked(16ULL);
        }
        const std::array<std::span<const Fp>, 8> u16_qvals = {
            wit.y_lo, wit.y_hi, y_hi_x256, wit.r, r_x16, wit.d0, wit.d1, wit.d2};
        const auto u16_mult = compute_u16_multiplicities(u16_qvals);

        const std::vector<TableRegistration> regs = {
            TableRegistration::make("acc", {16}),
            TableRegistration::make("y_lo", {16}),
            TableRegistration::make("y_hi", {16}),
            TableRegistration::make("r", {16}),
            TableRegistration::make("s", {16}),
            TableRegistration::make("d0", {16}),
            TableRegistration::make("d1", {16}),
            TableRegistration::make("d2", {16}),
            TableRegistration::make("m_u16", {T_U16_SIZE}),
        };
        const auto lay = JointMatrixLayout::build(0, false, regs, 1024, 64, reg, true, 4096);
        const std::array<std::span<const Fp>, 9> spans = {
            wit.acc_fp, wit.y_lo, wit.y_hi, wit.r, wit.s, wit.d0, wit.d1, wit.d2, u16_mult};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(180), spans, false);

        SatRoundShift12Cols cols;
        cols.acc  = PcsColRef{"acc",  0, 0, {16}, {}, false, false, false};
        cols.y_lo = PcsColRef{"y_lo", 0, 1, {16}, {}, false, false, false};
        cols.y_hi = PcsColRef{"y_hi", 0, 2, {16}, {}, false, false, false};
        cols.r    = PcsColRef{"r",    0, 3, {16}, {}, false, false, false};
        cols.s    = PcsColRef{"s",    0, 4, {16}, {}, false, false, false};
        cols.d0   = PcsColRef{"d0",   0, 5, {16}, {}, false, false, false};
        cols.d1   = PcsColRef{"d1",   0, 6, {16}, {}, false, false, false};
        cols.d2   = PcsColRef{"d2",   0, 7, {16}, {}, false, false, false};
        const PcsColRef mult_col{"m_u16", 0, 8, {T_U16_SIZE}, {}, false, false, false};

        Transcript tr_ok("R1_SAT_OK");
        ProverPcsSession pcs_ok(reg, make_seed(181), false);
        pcs_ok.register_tree(&tree, &tr_ok);
        const auto sat_prf = prove_sat_round_shift12("sat_r1", cols, mult_col, pcs_ok, tr_ok);

        auto check_sat_rejected = [&](const SatRoundShift12Cols& bad_cols, const PcsColRef& bad_mult) {
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tp("R1_SAT_P");
                ProverPcsSession pp(reg, make_seed(182), false);
                pp.register_tree(&tree, &tp);
                (void)prove_sat_round_shift12("sat_r1", bad_cols, bad_mult, pp, tp);
            }));
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tv("R1_SAT_V");
                VerifierPcsSession pv(reg);
                pv.register_tree(tree.commitment(), &tv);
                verify_sat_round_shift12("sat_r1", bad_cols, bad_mult, sat_prf, pv, tv);
            }));
        };

        // Virtual acc, virtual s, virtual y_lo, virtual mult_col -> all rejected immediately!
        {
            auto bc = cols;
            bc.acc.is_virtual = true;
            check_sat_rejected(bc, mult_col);
        }
        {
            auto bc = cols;
            bc.s.is_virtual = true;
            check_sat_rejected(bc, mult_col);
        }
        {
            auto bc = cols;
            bc.y_lo.is_virtual = true;
            check_sat_rejected(bc, mult_col);
        }
        {
            auto bm = mult_col;
            bm.is_virtual = true;
            check_sat_rejected(cols, bm);
        }
        // Shape mismatch, empty shape, non-empty kept_axes, or wrong mult_col shape -> all rejected!
        {
            auto bc = cols;
            bc.d0.full_shape = {8};
            check_sat_rejected(bc, mult_col);
        }
        {
            auto bc = cols;
            bc.r.kept_axes = {0U};
            check_sat_rejected(bc, mult_col);
        }
        {
            auto bm = mult_col;
            bm.full_shape = {16};
            check_sat_rejected(cols, bm);
        }
    }

    // 2. [MEDIUM] Multi-Axis Column full_shape & kept_axes Validation (ZeroCheck & LogUp)
    //    + 3. [MEDIUM] Enforce Zero Starting Claim in ZeroCheckMode::POINTWISE:
    {
        const std::vector<uint32_t> shp_2x2 = {2U, 2U};
        std::vector<Fp> a_2x2 = {Fp::zero(), Fp::one(), Fp::zero(), Fp::one()};  // j_idx on {2, 2}
        std::vector<Fp> mult_2x2 = {Fp::one(), Fp::one(), Fp::one(), Fp::one()};
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("a_2x2", {2U, 2U}),
            TableRegistration::make("m_2x2", {2U, 2U}),
        };
        const auto lay = JointMatrixLayout::build(0, false, regs, 64, 64, reg, true, 512);
        const std::array<std::span<const Fp>, 2> sp = {a_2x2, mult_2x2};
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(190), sp, false);

        const PcsColRef ref_2x2{"a_2x2", 0, 0, shp_2x2, {}, false, false, false};
        const PublicCol good_pub = PublicCol::physical_index(shp_2x2, {1U}, "j_idx");

        PointwisePolyCallback diff_cb;
        diff_cb.degree = 1U;
        diff_cb.priv_degree = 1U;
        diff_cb.eval_fp = [](const Fp* p, const Fp* b) -> Fp { return p[0] - b[0]; };
        diff_cb.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return p[0] - b[0]; };

        // Honest {2, 2} ZeroCheck succeeds
        ZeroCheckProof honest_zp;
        {
            Transcript tp("R1_ZC_2X2");
            ProverPcsSession pp(reg, make_seed(191), false);
            pp.register_tree(&tree, &tp);
            auto [zp, zout] = prove_gruen_zerocheck(
                "zc_2x2", ZeroCheckMode::POINTWISE, shp_2x2,
                std::array<PcsColRef, 1>{ref_2x2}, std::array<PublicCol, 1>{good_pub}, diff_cb, pp, tp);
            honest_zp = zp;
            (void)zout;
        }

        auto check_zc_rejected = [&](ZeroCheckMode mode,
                                     std::span<const PcsColRef> pcols,
                                     std::span<const PublicCol> bcols,
                                     const LinearForm* sf_opt = nullptr,
                                     std::span<const ExtField> tau_opt = {}) {
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tp("R1_ZC_BAD_P");
                ProverPcsSession pp(reg, make_seed(192), false);
                pp.register_tree(&tree, &tp);
                (void)prove_gruen_zerocheck("zc_bad", mode, shp_2x2, pcols, bcols, diff_cb, pp, tp, sf_opt, tau_opt);
            }));
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tv("R1_ZC_BAD_V");
                VerifierPcsSession pv(reg);
                pv.register_tree(tree.commitment(), &tv);
                auto cand = honest_zp;
                cand.mode = mode;
                (void)verify_gruen_zerocheck("zc_bad", mode, shp_2x2, pcols, bcols, diff_cb, cand, pv, tv, sf_opt, tau_opt);
            }));
        };

        // Passing PublicCol::physical_index({2}) or PublicCol::physical_index({4}) on {2, 2} MUST reject!
        const std::array<PcsColRef, 1> good_pcols = {ref_2x2};
        const std::array<PublicCol, 1> bad_pub_2 = {PublicCol::physical_index({2U})};
        const std::array<PublicCol, 1> bad_pub_4 = {PublicCol::physical_index({4U})};
        check_zc_rejected(ZeroCheckMode::POINTWISE, good_pcols, bad_pub_2);
        check_zc_rejected(ZeroCheckMode::POINTWISE, good_pcols, bad_pub_4);

        // Passing PcsColRef with flattened {4} or {2} shape, or unsorted/out-of-range kept_axes on {2, 2} MUST reject!
        const std::array<PublicCol, 1> good_bcols = {good_pub};
        const std::array<PcsColRef, 1> bad_priv_flat = {PcsColRef{"a_2x2", 0, 0, {4U}, {}, false, false, false}};
        const std::array<PcsColRef, 1> bad_priv_unsorted = {PcsColRef{"a_2x2", 0, 0, shp_2x2, {1U, 0U}, false, false, false}};
        const std::array<PcsColRef, 1> bad_priv_oob = {PcsColRef{"a_2x2", 0, 0, shp_2x2, {2U}, false, false, false}};
        check_zc_rejected(ZeroCheckMode::POINTWISE, bad_priv_flat, good_bcols);
        check_zc_rejected(ZeroCheckMode::POINTWISE, bad_priv_unsorted, good_bcols);
        check_zc_rejected(ZeroCheckMode::POINTWISE, bad_priv_oob, good_bcols);

        // Lazy-broadcast virtual PcsColRef with matching full_shape={2, 2} and sorted kept_axes={1U} succeeds,
        // while mismatched virtual buffer length is rejected!
        {
            const PcsColRef virt_bcast{"v_j", 0, 0, shp_2x2, {1U}, false, true, true};
            const std::array<ExtField, 2> vbuf_ok = {ExtField::zero(), ExtField::one()};
            const std::array<ExtField, 4> vbuf_bad_len = {ExtField::zero(), ExtField::one(), ExtField::zero(), ExtField::one()};
            PointwisePolyCallback vcb;
            vcb.degree = 1U;
            vcb.priv_degree = 1U;
            vcb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] - p[1]; };

            Transcript tp("R1_VIRT_BCAST");
            ProverPcsSession pp(reg, make_seed(193), false);
            pp.register_tree(&tree, &tp);
            const std::array<PcsColRef, 2> vpcols = {ref_2x2, virt_bcast};
            const std::array<VirtualExtColData, 1> vdata_ok = {VirtualExtColData{vbuf_ok}};
            auto [vzp, vzout] = prove_gruen_zerocheck(
                "zc_vb", ZeroCheckMode::POINTWISE, shp_2x2, vpcols, {}, vcb, pp, tp, nullptr, {}, vdata_ok);
            ARCHZKP_CHECK(vzout.endpoint.size() == 2U);

            Transcript tv("R1_VIRT_BCAST");
            VerifierPcsSession pv(reg);
            pv.register_tree(tree.commitment(), &tv);
            (void)verify_gruen_zerocheck("zc_vb", ZeroCheckMode::POINTWISE, shp_2x2, vpcols, {}, vcb, vzp, pv, tv);

            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tbad("R1_VIRT_BADLEN");
                ProverPcsSession pbad(reg, make_seed(194), false);
                pbad.register_tree(&tree, &tbad);
                const std::array<VirtualExtColData, 1> vdata_bad = {VirtualExtColData{vbuf_bad_len}};
                (void)prove_gruen_zerocheck(
                    "zc_vb_bad", ZeroCheckMode::POINTWISE, shp_2x2, vpcols, {}, vcb, pbad, tbad, nullptr, {}, vdata_bad);
            }));
        }

        // [MEDIUM] ZeroCheckMode::POINTWISE MUST reject non-null start_form_opt (even zero!) & non-empty tau_given;
        //          ZeroCheckMode::SUM MUST reject non-empty tau_given!
        {
            LinearForm zero_sf;
            LinearForm nonzero_sf;
            nonzero_sf.add_const(ExtField::one());
            const std::array<ExtField, 2> fake_tau = {ExtField::one(), ExtField::zero()};
            check_zc_rejected(ZeroCheckMode::POINTWISE, good_pcols, good_bcols, &zero_sf, {});
            check_zc_rejected(ZeroCheckMode::POINTWISE, good_pcols, good_bcols, &nonzero_sf, {});
            check_zc_rejected(ZeroCheckMode::POINTWISE, good_pcols, good_bcols, nullptr, fake_tau);
            check_zc_rejected(ZeroCheckMode::SUM, good_pcols, good_bcols, &zero_sf, fake_tau);
        }

        // LogUp on {2, 2}: passing PublicCol::physical_index({2}) on {2, 2} query or table MUST reject!
        {
            LogUpQuerySpec q_ok;
            q_ok.label = "q_2x2";
            q_ok.full_shape = shp_2x2;
            q_ok.cols = {LookupAffineCol::from_priv(ref_2x2)};
            q_ok.mu_is_public = true;
            q_ok.mu_pub = PublicCol::const_one(shp_2x2);

            LogUpTableSpec t_ok;
            t_ok.label = "t_2x2";
            t_ok.full_shape = shp_2x2;
            t_ok.cols = {LookupAffineCol::from_priv(ref_2x2)};
            t_ok.mult_is_public = false;
            t_ok.mult_priv = PcsColRef{"m_2x2", 0, 1, shp_2x2, {}, false, false, false};

            Transcript tp_lu("R1_LU_2X2");
            ProverPcsSession pp_lu(reg, make_seed(195), false);
            pp_lu.register_tree(&tree, &tp_lu);
            const auto honest_lu = prove_logup_gkr("lu_2x2", std::array<LogUpQuerySpec, 1>{q_ok}, t_ok, pp_lu, tp_lu);

            auto check_lu_rejected = [&](const LogUpQuerySpec& bq, const LogUpTableSpec& bt) {
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tp("R1_LU_BAD_P");
                    ProverPcsSession pp(reg, make_seed(196), false);
                    pp.register_tree(&tree, &tp);
                    (void)prove_logup_gkr("lu_bad", std::array<LogUpQuerySpec, 1>{bq}, bt, pp, tp);
                }));
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tv("R1_LU_BAD_V");
                    VerifierPcsSession pv(reg);
                    pv.register_tree(tree.commitment(), &tv);
                    verify_logup_gkr("lu_bad", std::array<LogUpQuerySpec, 1>{bq}, bt, honest_lu, pv, tv);
                }));
            };

            {
                auto bq = q_ok;
                bq.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({2U}))};
                check_lu_rejected(bq, t_ok);
            }
            {
                auto bt = t_ok;
                bt.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({2U}))};
                check_lu_rejected(q_ok, bt);
            }
            {
                auto bt = t_ok;
                bt.mult_priv.full_shape = {4U};
                check_lu_rejected(q_ok, bt);
            }
        }
    }

    // 4. [LOW] gkr_layer_shape(k) extended to k <= 56 (3-axis {2^20, 2^20, 2^(k-40)} for 47 <= k <= 56):
    {
        const std::vector<uint32_t> ql_50 = {50U};  // Traverses layers k = 0..49 (hits 3-axis k = 47, 48, 49!)
        const uint32_t tl_16 = 16U;
        const size_t nbytes = LogUpGkrProof::exact_wire_bytes(ql_50, tl_16);
        std::vector<uint8_t> raw(nbytes, 0U);
        raw[168] = 1U;  // Non-zero z_nz
        BinaryReader br(raw);
        const auto lu_50 = LogUpGkrProof::deserialize(br, ql_50, tl_16);
        ARCHZKP_CHECK(br.remaining() == 0);
        ARCHZKP_CHECK(lu_50.query_trees[0].layer_proofs.back().num_vars == 49U);

        const std::vector<TableRegistration> regs_50 = {TableRegistration::make("dummy", {16U})};
        const auto lay_50 = JointMatrixLayout::build(0, false, regs_50, 64, 64, reg, true, 8192);
        MasterTreeCommitment comm_50;
        comm_50.layout = lay_50;

        const std::vector<uint32_t> shp_50 = {1048576U, 1048576U, 1024U};  // 2^20 * 2^20 * 2^10 = 2^50
        LogUpQuerySpec qs_50;
        qs_50.label = "q_50";
        qs_50.full_shape = shp_50;
        qs_50.cols = {LookupAffineCol::from_pub(PublicCol::const_one(shp_50))};
        qs_50.mu_is_public = true;
        qs_50.mu_pub = PublicCol::const_one(shp_50);

        LogUpTableSpec ts_50;
        ts_50.label = "t_u16";
        ts_50.full_shape = {T_U16_SIZE};
        ts_50.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        ts_50.mult_is_public = true;
        ts_50.mult_pub = PublicCol::const_one({T_U16_SIZE});

        Transcript tr_50("GKR_K49_3AXIS");
        VerifierPcsSession pcs_50(reg);
        pcs_50.register_tree(comm_50, &tr_50);
        verify_logup_gkr("lu_k49", std::array<LogUpQuerySpec, 1>{qs_50}, ts_50, lu_50, pcs_50, tr_50);
        ARCHZKP_CHECK(pcs_50.num_claims() > 50);
    }

    // 5. [LOW] Aggregate Row-Count Guard in prove_logup_gkr & verify_logup_gkr (sum_query_rows + tbl_rows <= 2^57):
    {
        const std::vector<TableRegistration> regs_rc = {TableRegistration::make("dummy", {16U})};
        const auto lay_rc = JointMatrixLayout::build(0, false, regs_rc, 64, 64, reg, true, 512);
        std::vector<Fp> dummy_fp(16, Fp::zero());
        const std::array<std::span<const Fp>, 1> sp_rc = {dummy_fp};
        const auto tree_rc = JointMasterTree::commit_fp(lay_rc, make_seed(200), sp_rc, false);

        const std::vector<uint32_t> shp_56 = {65536U, 131072U, 262144U, 32U};  // 2^16 * 2^17 * 2^18 * 2^5 = 2^56
        LogUpQuerySpec q_56;
        q_56.label = "q_56";
        q_56.full_shape = shp_56;
        q_56.cols = {LookupAffineCol::from_pub(PublicCol::const_one(shp_56))};
        q_56.mu_is_public = true;
        q_56.mu_pub = PublicCol::const_one(shp_56);

        LogUpTableSpec t_16;
        t_16.label = "t_u16";
        t_16.full_shape = {T_U16_SIZE};
        t_16.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        t_16.mult_is_public = true;
        t_16.mult_pub = PublicCol::const_one({T_U16_SIZE});

        // 2 * 2^56 + 65536 = 2^57 + 65536 > 2^57 AND 3 * 2^56 > 2^57 -> BOTH rejected by prover and verifier!
        const std::array<LogUpQuerySpec, 2> two_q56 = {q_56, q_56};
        const std::array<LogUpQuerySpec, 3> three_q56 = {q_56, q_56, q_56};
        LogUpGkrProof dummy_lu;

        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tp("R1_RC_P2");
            ProverPcsSession pp(reg, make_seed(201), false);
            pp.register_tree(&tree_rc, &tp);
            (void)prove_logup_gkr("rc_2", two_q56, t_16, pp, tp);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tv("R1_RC_V2");
            VerifierPcsSession pv(reg);
            pv.register_tree(tree_rc.commitment(), &tv);
            verify_logup_gkr("rc_2", two_q56, t_16, dummy_lu, pv, tv);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tp("R1_RC_P3");
            ProverPcsSession pp(reg, make_seed(202), false);
            pp.register_tree(&tree_rc, &tp);
            (void)prove_logup_gkr("rc_3", three_q56, t_16, pp, tp);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tv("R1_RC_V3");
            VerifierPcsSession pv(reg);
            pv.register_tree(tree_rc.commitment(), &tv);
            verify_logup_gkr("rc_3", three_q56, t_16, dummy_lu, pv, tv);
        }));
    }

    // 6. [LOW] Fp Accumulation in compute_u16_multiplicities & Uninitialized PublicCol / mu_pub Guard:
    {
        // Two large field weights (p - 5) and 10 MUST sum to exact 5 mod GOLDILOCKS_P (not wrap mod 2^64)!
        const std::array<Fp, 2> vals = {Fp::from_raw_unchecked(42ULL), Fp::from_raw_unchecked(42ULL)};
        const std::array<Fp, 2> weights = {
            Fp::from_raw_unchecked(GOLDILOCKS_P - 5ULL),
            Fp::from_raw_unchecked(10ULL),
        };
        const std::array<std::span<const Fp>, 1> qv_sp = {vals};
        const std::array<std::span<const Fp>, 1> qm_sp = {weights};
        const auto mults = compute_u16_multiplicities(qv_sp, qm_sp);
        ARCHZKP_CHECK(mults.size() == T_U16_SIZE);
        ARCHZKP_CHECK(mults[42] == Fp::from_raw_unchecked(5ULL));
        ARCHZKP_CHECK(mults[0] == Fp::zero());

        // Default-constructed PublicCol{} has PublicColKind::UNINITIALIZED and is rejected everywhere!
        PublicCol uninit_pub{};
        ARCHZKP_CHECK(uninit_pub.kind == PublicColKind::UNINITIALIZED);
        ARCHZKP_CHECK(!uninit_pub.is_base_field());
        ARCHZKP_CHECK(expect_throws([&]() { (void)uninit_pub.sub_size(); }));
        ARCHZKP_CHECK(expect_throws([&]() { (void)LookupAffineCol::from_pub(uninit_pub); }));

        const std::vector<TableRegistration> regs_u = {TableRegistration::make("q", {4U})};
        const auto lay_u = JointMatrixLayout::build(0, false, regs_u, 64, 64, reg, true, 512);
        std::vector<Fp> q_dat(4, Fp::zero());
        const std::array<std::span<const Fp>, 1> sp_u = {q_dat};
        const auto tree_u = JointMasterTree::commit_fp(lay_u, make_seed(210), sp_u, false);

        // LogUpQuerySpec with mu_is_public == true but default uninitialized mu_pub{} -> rejected!
        LogUpQuerySpec q_uninit_mu;
        q_uninit_mu.label = "q_uninit";
        q_uninit_mu.full_shape = {4U};
        q_uninit_mu.cols = {LookupAffineCol::from_priv(PcsColRef{"q", 0, 0, {4U}, {}, false, false, false})};
        q_uninit_mu.mu_is_public = true;  // mu_pub intentionally left default-constructed!

        LogUpTableSpec t_valid;
        t_valid.label = "t_u16";
        t_valid.full_shape = {T_U16_SIZE};
        t_valid.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        t_valid.mult_is_public = true;
        t_valid.mult_pub = PublicCol::const_one({T_U16_SIZE});

        LogUpGkrProof dummy_prf;
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tp("R1_UNINIT_MU_P");
            ProverPcsSession pp(reg, make_seed(211), false);
            pp.register_tree(&tree_u, &tp);
            (void)prove_logup_gkr("lu_uninit_mu", std::array<LogUpQuerySpec, 1>{q_uninit_mu}, t_valid, pp, tp);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tv("R1_UNINIT_MU_V");
            VerifierPcsSession pv(reg);
            pv.register_tree(tree_u.commitment(), &tv);
            verify_logup_gkr("lu_uninit_mu", std::array<LogUpQuerySpec, 1>{q_uninit_mu}, t_valid, dummy_prf, pv, tv);
        }));

        // LogUpTableSpec with mult_is_public == true but default uninitialized mult_pub{} -> rejected!
        LogUpQuerySpec q_valid = q_uninit_mu;
        q_valid.mu_pub = PublicCol::const_one({4U});
        LogUpTableSpec t_uninit_mult = t_valid;
        t_uninit_mult.mult_pub = PublicCol{};
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tp("R1_UNINIT_MULT_P");
            ProverPcsSession pp(reg, make_seed(212), false);
            pp.register_tree(&tree_u, &tp);
            (void)prove_logup_gkr("lu_uninit_mult", std::array<LogUpQuerySpec, 1>{q_valid}, t_uninit_mult, pp, tp);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tv("R1_UNINIT_MULT_V");
            VerifierPcsSession pv(reg);
            pv.register_tree(tree_u.commitment(), &tv);
            verify_logup_gkr("lu_uninit_mult", std::array<LogUpQuerySpec, 1>{q_valid}, t_uninit_mult, dummy_prf, pv, tv);
        }));
    }

    // 7. Round-2 Audit Regressions:
    //    (a) prove_sum_bridge & verify_sum_bridge reject is_virtual == true on lhs/rhs_priv_cols
    //    (b) prove_auth_fold & verify_auth_fold reject src_ref.full_shape != full_shape and folded_ref.full_shape != kept_shape
    //    (c) validate_zerocheck_inputs rejects priv_cols.size() > 1024U
    {
        const std::vector<TableRegistration> regs_r2 = {
            TableRegistration::make("src_4x4", {4U, 4U}),
            TableRegistration::make("fld_4", {4U}),
        };
        const auto lay_r2 = JointMatrixLayout::build(0, false, regs_r2, 64, 64, reg, true, 512);
        std::vector<Fp> src_dat(16, Fp::one());
        std::vector<Fp> fld_dat(4, Fp::one());
        const std::array<std::span<const Fp>, 2> sp_r2 = {src_dat, fld_dat};
        const auto tree_r2 = JointMasterTree::commit_fp(lay_r2, make_seed(220), sp_r2, false);

        const PcsColRef good_src{"src_4x4", 0, 0, {4U, 4U}, {}, false, false, false};
        const PcsColRef good_fld{"fld_4", 0, 1, {4U}, {}, false, false, false};
        const std::array<uint32_t, 2> shp_4x4 = {4U, 4U};
        const std::array<uint32_t, 1> fax_1 = {1U};
        const std::array<ExtField, 2> alf_2 = {ExtField::one(), ExtField::zero()};

        // (a) SumBridge virtual column guard (both lhs and rhs, prover and verifier)
        {
            PointwisePolyCallback id_cb;
            id_cb.degree = 1U;
            id_cb.priv_degree = 1U;
            id_cb.eval_fp = [](const Fp* p, const Fp*) -> Fp { return p[0]; };
            id_cb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0]; };

            const PcsColRef virt_4{"v_4", 0, 1, {4U}, {}, false, true, true};
            const std::array<uint32_t, 1> shp_4 = {4U};
            const std::array<PcsColRef, 1> good_col = {good_fld};
            const std::array<PcsColRef, 1> bad_virt = {virt_4};

            // Build an honest SumBridgeProof so verifier tests specifically hit the is_virtual guard
            SumBridgeProof honest_sb;
            {
                Transcript tp("R2_SB_OK");
                ProverPcsSession pp(reg, make_seed(221), false);
                pp.register_tree(&tree_r2, &tp);
                honest_sb = prove_sum_bridge("sb_ok", ExtField(Fp::from_raw_unchecked(4ULL)),
                                             shp_4, good_col, {}, id_cb,
                                             shp_4, good_col, {}, id_cb, pp, tp);
            }

            auto check_sb_rejected = [&](std::span<const PcsColRef> lhs_c, std::span<const PcsColRef> rhs_c) {
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tp("R2_SB_BAD_P");
                    ProverPcsSession pp(reg, make_seed(222), false);
                    pp.register_tree(&tree_r2, &tp);
                    (void)prove_sum_bridge("sb_bad", ExtField(Fp::from_raw_unchecked(4ULL)),
                                           shp_4, lhs_c, {}, id_cb, shp_4, rhs_c, {}, id_cb, pp, tp);
                }));
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tv("R2_SB_BAD_V");
                    VerifierPcsSession pv(reg);
                    pv.register_tree(tree_r2.commitment(), &tv);
                    verify_sum_bridge("sb_bad", shp_4, lhs_c, {}, id_cb, shp_4, rhs_c, {}, id_cb, honest_sb, pv, tv);
                }));
            };
            check_sb_rejected(bad_virt, good_col);
            check_sb_rejected(good_col, bad_virt);
        }

        // (b) AuthFold full_shape / kept_shape & broadcast-scalar guards (prover & verifier)
        {
            auto check_af_rejected = [&](const PcsColRef& sref, const PcsColRef& fref) {
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tp("R2_AF_BAD_P");
                    ProverPcsSession pp(reg, make_seed(223), false);
                    pp.register_tree(&tree_r2, &tp);
                    prove_auth_fold("af_bad", sref, fref, shp_4x4, fax_1, alf_2, pp, tp);
                }));
                ARCHZKP_CHECK(expect_throws([&]() {
                    Transcript tv("R2_AF_BAD_V");
                    VerifierPcsSession pv(reg);
                    pv.register_tree(tree_r2.commitment(), &tv);
                    verify_auth_fold("af_bad", sref, fref, shp_4x4, fax_1, alf_2, pv, tv);
                }));
            };

            // src_ref.full_shape = {16} != {4, 4}
            {
                auto bad_s = good_src;
                bad_s.full_shape = {16U};
                check_af_rejected(bad_s, good_fld);
            }
            // folded_ref.full_shape = {2, 2} != kept_shape {4}
            {
                auto bad_f = good_fld;
                bad_f.full_shape = {2U, 2U};
                check_af_rejected(good_src, bad_f);
            }
            // folded_ref.full_shape = {8} != kept_shape {4}
            {
                auto bad_f = good_fld;
                bad_f.full_shape = {8U};
                check_af_rejected(good_src, bad_f);
            }
            // is_single_elem = true rejected
            {
                auto bad_s = good_src;
                bad_s.is_single_elem = true;
                check_af_rejected(bad_s, good_fld);
            }
            {
                auto bad_f = good_fld;
                bad_f.is_single_elem = true;
                check_af_rejected(good_src, bad_f);
            }
        }

        // (c) ZeroCheck priv_cols.size() <= 1024U cap (matching ZeroCheckProof::deserialize)
        {
            std::vector<PcsColRef> too_many_cols(1025U, good_fld);
            PointwisePolyCallback cb_zero;
            cb_zero.degree = 1U;
            cb_zero.priv_degree = 1U;
            cb_zero.eval_ext = [](const ExtField*, const ExtField*) -> ExtField { return ExtField::zero(); };
            const std::array<uint32_t, 1> shp_4 = {4U};
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tp("R2_ZC_CAP_P");
                ProverPcsSession pp(reg, make_seed(224), false);
                pp.register_tree(&tree_r2, &tp);
                (void)prove_gruen_zerocheck("zc_cap", ZeroCheckMode::POINTWISE, shp_4, too_many_cols, {}, cb_zero, pp, tp);
            }));
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tv("R2_ZC_CAP_V");
                VerifierPcsSession pv(reg);
                pv.register_tree(tree_r2.commitment(), &tv);
                ZeroCheckProof dummy_zp;
                (void)verify_gruen_zerocheck("zc_cap", ZeroCheckMode::POINTWISE, shp_4, too_many_cols, {}, cb_zero, dummy_zp, pv, tv);
            }));
        }
    }

    std::cout << "  [OK] Round-1 & Round-2 IOP audit regressions passed (SatRoundShift12 non-virtual, multi-axis shape/kept_axes, "
                 "POINTWISE start_form=null, GKR k<=56, LogUp row-count<=2^57, Fp u16 mults, uninitialized PublicCol, "
                 "SumBridge non-virtual, AuthFold shape checks & ZeroCheck 1024-col cap)\n"
              << std::flush;
}

void test_logup_star_and_jagged_reduction_v2() {
    for (const auto reg_enum : {SecurityRegime::CA_D2, SecurityRegime::JOHNSON_OOD}) {
        const auto reg = RegimeParams::make_fast_test(reg_enum);
        const uint64_t b_tail = static_cast<uint64_t>(reg.per_opening_blinding_slots());
        const std::string rtag = regime_to_string(reg_enum);

        // --------------------------------------------------------------------
        // Part A: LogUp* (ePrint 2025/946) multi-query (1-col shift + 2-col combo),
        //         CPU == CUDA bit-exact parity, wire round-trip & tamper rejection!
        // --------------------------------------------------------------------
        {
            constexpr uint32_t kTblLog2 = 6U;
            constexpr uint64_t kTblSize = 1ULL << kTblLog2;
            std::vector<Fp> pub_table(kTblSize);
            for (uint64_t k = 0; k < kTblSize; ++k) {
                pub_table[static_cast<size_t>(k)] = Fp::from_raw_unchecked((k * 997ULL + 12345ULL) % GOLDILOCKS_P);
            }
            const PublicCol tbl_pub = PublicCol::explicit_fp("pub_t", {static_cast<uint32_t>(kTblSize)}, pub_table);

            // Query 0: shape {8, 4} (32 elems), idx = q0_idx + 10 in [10, 41]
            std::vector<Fp> q0_idx(32), q0_val(32);
            for (size_t i = 0; i < 32; ++i) {
                const uint64_t raw = (i * 7ULL + 3ULL) % 32ULL;
                q0_idx[i] = Fp::from_raw_unchecked(raw);
                q0_val[i] = pub_table[static_cast<size_t>(raw + 10ULL)];
            }
            // Query 1: shape {16}, idx = 2 * q1_hi + q1_lo + 3 in [3, 34]
            std::vector<Fp> q1_hi(16), q1_lo(16), q1_val(16);
            for (size_t i = 0; i < 16; ++i) {
                const uint64_t hi = (i * 5ULL + 1ULL) % 16ULL;
                const uint64_t lo = (i * 3ULL) & 1ULL;
                q1_hi[i] = Fp::from_raw_unchecked(hi);
                q1_lo[i] = Fp::from_raw_unchecked(lo);
                q1_val[i] = pub_table[static_cast<size_t>(2ULL * hi + lo + 3ULL)];
            }

            const std::vector<TableRegistration> t0_regs = {
                TableRegistration::make("q0_idx", {8U, 4U}),
                TableRegistration::make("q1_hi", {16U}),
                TableRegistration::make("q1_lo", {16U}),
            };
            const auto t0_lay = JointMatrixLayout::build(0U, false, t0_regs, 64ULL, b_tail, reg, true, 1024ULL);
            const std::array<std::span<const Fp>, 3> t0_sp = {q0_idx, q1_hi, q1_lo};
            const auto t0_tree = JointMasterTree::commit_fp(t0_lay, make_seed(230), t0_sp, false);

            Transcript tr_pts("LOGUP_STAR_PTS_" + rtag);
            const auto r0 = tr_pts.squeeze_ext_vec("r0", 5U);
            const auto r1 = tr_pts.squeeze_ext_vec("r1", 4U);
            const auto betas = tr_pts.squeeze_ext_vec("betas", 2U);

            auto eval_fp_mle = [](std::span<const Fp> vec, std::span<const ExtField> pt) -> ExtField {
                const auto eq = build_eq_table(pt);
                ExtField acc = ExtField::zero();
                for (size_t i = 0; i < vec.size(); ++i) acc += eq[i] * vec[i];
                return acc;
            };
            const ExtField v0_hat = eval_fp_mle(q0_val, r0);
            const ExtField v1_hat = eval_fp_mle(q1_val, r1);

            const std::array<LogUpStarPushforwardInput, 2> pf_in = {{
                {q0_idx, Fp::one(), Fp::from_raw_unchecked(10ULL), {}, Fp::zero(), r0, betas[0]},
                {q1_hi, Fp::from_raw_unchecked(2ULL), Fp::from_raw_unchecked(3ULL), q1_lo, Fp::one(), r1, betas[1]},
            }};
            const auto m_push_cpu = compute_logup_star_pushforward(kTblSize, pf_in, /*prefer_cuda=*/false);
            ARCHZKP_CHECK(m_push_cpu.size() == kTblSize);

            ExtField check_ip = ExtField::zero();
            for (size_t k = 0; k < kTblSize; ++k) check_ip += m_push_cpu[k] * pub_table[k];
            ARCHZKP_CHECK(check_ip == betas[0] * v0_hat + betas[1] * v1_hat);

            if (is_cuda_available()) {
                const auto m_push_gpu = compute_logup_star_pushforward(kTblSize, pf_in, /*prefer_cuda=*/true);
                ARCHZKP_CHECK(m_push_gpu == m_push_cpu);
            }

            const std::vector<TableRegistration> t1_regs = {
                TableRegistration::make("m_push", {static_cast<uint32_t>(kTblSize)}),
            };
            const auto t1_lay = JointMatrixLayout::build(1U, true, t1_regs, 64ULL, b_tail, reg, false);
            const std::array<std::span<const ExtField>, 1> t1_sp = {m_push_cpu};
            const auto t1_tree = JointMasterTree::commit_ext(t1_lay, make_seed(231), t1_sp, false);

            const PcsColRef r_q0{"q0_idx", 0U, 0U, {8U, 4U}, {}, false, false, false};
            const PcsColRef r_q1h{"q1_hi", 0U, 1U, {16U}, {}, false, false, false};
            const PcsColRef r_q1l{"q1_lo", 0U, 2U, {16U}, {}, false, false, false};
            const PcsColRef r_mp{"m_push", 1U, 0U, {static_cast<uint32_t>(kTblSize)}, {}, false, true, false};
            const std::array<uint32_t, 2> qlogs = {5U, 4U};

            auto run_star = [&](bool prefer_cuda) {
                Transcript tp("LOGUP_STAR_E2E_" + rtag);
                ProverPcsSession pp(reg, make_seed(232), prefer_cuda);
                pp.register_tree(&t0_tree, &tp);
                pp.register_tree(&t1_tree, &tp);

                const HiddenScalarRef h0 = pp.mask_scalar(v0_hat);
                const HiddenScalarRef h1 = pp.mask_scalar(v1_hat);
                tp.absorb_ext("v0_shown", h0.shown);
                tp.absorb_ext("v1_shown", h1.shown);

                const std::array<LogUpStarQuerySpec, 2> specs = {{
                    {"q0", {8U, 4U}, LookupAffineCol::from_priv(r_q0, Fp::one(), Fp::from_raw_unchecked(10ULL)), r0, h0},
                    {"q1", {16U}, LookupAffineCol::from_priv2(r_q1h, Fp::from_raw_unchecked(2ULL), r_q1l, Fp::one(), Fp::from_raw_unchecked(3ULL)), r1, h1},
                }};
                const auto star_pf = prove_logup_star("star_v2", specs, betas, r_mp, tbl_pub, pp, tp);
                const auto pcs_pf = pp.finalize_and_prove(tp);

                BinaryWriter bw;
                star_pf.serialize(bw);
                ARCHZKP_CHECK(bw.size() == LogUpStarProof::exact_wire_bytes(qlogs, kTblLog2));
                BinaryReader br(bw.data());
                const auto parsed = LogUpStarProof::deserialize(br, qlogs, kTblLog2);
                ARCHZKP_CHECK(br.eof());

                // Honest verify
                {
                    Transcript tv("LOGUP_STAR_E2E_" + rtag);
                    VerifierPcsSession pv(reg);
                    pv.register_tree(t0_tree.commitment(), &tv);
                    pv.register_tree(t1_tree.commitment(), &tv);
                    const uint32_t s0 = pv.alloc_mask_slots(1U);
                    const uint32_t s1 = pv.alloc_mask_slots(1U);
                    const HiddenScalarRef vh0{s0, h0.shown, ExtField::one()};
                    const HiddenScalarRef vh1{s1, h1.shown, ExtField::one()};
                    tv.absorb_ext("v0_shown", vh0.shown);
                    tv.absorb_ext("v1_shown", vh1.shown);
                    const std::array<LogUpStarQuerySpec, 2> vspecs = {{
                        {"q0", {8U, 4U}, specs[0].index_col, r0, vh0},
                        {"q1", {16U}, specs[1].index_col, r1, vh1},
                    }};
                    verify_logup_star("star_v2", vspecs, betas, r_mp, tbl_pub, parsed, pv, tv);
                    pv.finalize_and_verify(pcs_pf, tv);
                }

                // Tamper 1: mutate eval_sc_proof round polynomial -> rejected
                {
                    auto bad = parsed;
                    bad.eval_sc_proof.round_scalars[0] += ExtField::one();
                    ARCHZKP_CHECK(expect_throws([&]() {
                        Transcript tv("LOGUP_STAR_E2E_" + rtag);
                        VerifierPcsSession pv(reg);
                        pv.register_tree(t0_tree.commitment(), &tv);
                        pv.register_tree(t1_tree.commitment(), &tv);
                        const HiddenScalarRef vh0{pv.alloc_mask_slots(1U), h0.shown, ExtField::one()};
                        const HiddenScalarRef vh1{pv.alloc_mask_slots(1U), h1.shown, ExtField::one()};
                        tv.absorb_ext("v0_shown", vh0.shown);
                        tv.absorb_ext("v1_shown", vh1.shown);
                        const std::array<LogUpStarQuerySpec, 2> vspecs = {{
                            {"q0", {8U, 4U}, specs[0].index_col, r0, vh0},
                            {"q1", {16U}, specs[1].index_col, r1, vh1},
                        }};
                        verify_logup_star("star_v2", vspecs, betas, r_mp, tbl_pub, bad, pv, tv);
                        pv.finalize_and_verify(pcs_pf, tv);
                    }));
                }

                // Tamper 2: mutate pushforward_gkr.z_nz -> rejected
                {
                    auto bad = parsed;
                    bad.pushforward_gkr.z_nz += ExtField::one();
                    ARCHZKP_CHECK(expect_throws([&]() {
                        Transcript tv("LOGUP_STAR_E2E_" + rtag);
                        VerifierPcsSession pv(reg);
                        pv.register_tree(t0_tree.commitment(), &tv);
                        pv.register_tree(t1_tree.commitment(), &tv);
                        const HiddenScalarRef vh0{pv.alloc_mask_slots(1U), h0.shown, ExtField::one()};
                        const HiddenScalarRef vh1{pv.alloc_mask_slots(1U), h1.shown, ExtField::one()};
                        tv.absorb_ext("v0_shown", vh0.shown);
                        tv.absorb_ext("v1_shown", vh1.shown);
                        const std::array<LogUpStarQuerySpec, 2> vspecs = {{
                            {"q0", {8U, 4U}, specs[0].index_col, r0, vh0},
                            {"q1", {16U}, specs[1].index_col, r1, vh1},
                        }};
                        verify_logup_star("star_v2", vspecs, betas, r_mp, tbl_pub, bad, pv, tv);
                        pv.finalize_and_verify(pcs_pf, tv);
                    }));
                }

                // Tamper 3: wrong claimed value (+1) -> rejected
                {
                    ARCHZKP_CHECK(expect_throws([&]() {
                        Transcript tv("LOGUP_STAR_E2E_" + rtag);
                        VerifierPcsSession pv(reg);
                        pv.register_tree(t0_tree.commitment(), &tv);
                        pv.register_tree(t1_tree.commitment(), &tv);
                        const HiddenScalarRef vh0{pv.alloc_mask_slots(1U), h0.shown + ExtField::one(), ExtField::one()};
                        const HiddenScalarRef vh1{pv.alloc_mask_slots(1U), h1.shown, ExtField::one()};
                        tv.absorb_ext("v0_shown", vh0.shown);
                        tv.absorb_ext("v1_shown", vh1.shown);
                        const std::array<LogUpStarQuerySpec, 2> vspecs = {{
                            {"q0", {8U, 4U}, specs[0].index_col, r0, vh0},
                            {"q1", {16U}, specs[1].index_col, r1, vh1},
                        }};
                        verify_logup_star("star_v2", vspecs, betas, r_mp, tbl_pub, parsed, pv, tv);
                        pv.finalize_and_verify(pcs_pf, tv);
                    }));
                }
                return bw.data();
            };

            const auto star_wire_cpu = run_star(false);
            if (is_cuda_available()) {
                const auto star_wire_gpu = run_star(true);
                ARCHZKP_CHECK(star_wire_gpu == star_wire_cpu);
            }
        }

        // --------------------------------------------------------------------
        // Part A2: MSB-Paired LogUp* (n=4096 -> ell=13 exercises GPU GKR path!)
        //          testing from_priv_msb_pair + SCALED_EQ_POINT_MSB_PAIR CPU==CUDA parity!
        // --------------------------------------------------------------------
        {
            constexpr uint32_t kTblLog2 = 8U;
            constexpr uint64_t kTblSize = 1ULL << kTblLog2;
            constexpr uint32_t kSubN = 4096U;
            std::vector<Fp> pub_table(kTblSize);
            for (uint64_t k = 0; k < kTblSize; ++k) {
                pub_table[static_cast<size_t>(k)] = Fp::from_raw_unchecked((k * 131071ULL + 777ULL) % GOLDILOCKS_P);
            }
            const PublicCol tbl_pub = PublicCol::explicit_fp("pub_t256", {static_cast<uint32_t>(kTblSize)}, pub_table);

            std::vector<Fp> q_base(kSubN), q_val0(kSubN), q_val1(kSubN);
            for (size_t i = 0; i < kSubN; ++i) {
                const uint64_t raw = (i * 13ULL + 7ULL) % 128ULL;
                q_base[i] = Fp::from_raw_unchecked(raw);
                q_val0[i] = pub_table[static_cast<size_t>(raw + 5ULL)];
                q_val1[i] = pub_table[static_cast<size_t>(raw + 120ULL)];
            }

            const std::vector<TableRegistration> t0_regs = {TableRegistration::make("q_base", {64U, 64U})};
            const auto t0_lay = JointMatrixLayout::build(0U, false, t0_regs, 256ULL, b_tail, reg, true, 2048ULL);
            const std::array<std::span<const Fp>, 1> t0_sp = {q_base};
            const auto t0_tree = JointMasterTree::commit_fp(t0_lay, make_seed(235), t0_sp, false);

            Transcript tr_pts("LOGUP_STAR_PAIR_" + rtag);
            const auto rp = tr_pts.squeeze_ext_vec("rp", 12U);
            const auto bpair = tr_pts.squeeze_ext_vec("bpair", 2U);

            const auto eq_rp = build_eq_table(rp);
            ExtField v0_hat = ExtField::zero(), v1_hat = ExtField::zero();
            for (size_t i = 0; i < kSubN; ++i) {
                v0_hat += eq_rp[i] * q_val0[i];
                v1_hat += eq_rp[i] * q_val1[i];
            }

            const std::array<LogUpStarPushforwardInput, 2> pf_in = {{
                {q_base, Fp::one(), Fp::from_raw_unchecked(5ULL), {}, Fp::zero(), rp, bpair[0]},
                {q_base, Fp::one(), Fp::from_raw_unchecked(120ULL), {}, Fp::zero(), rp, bpair[1]},
            }};
            const auto m_push = compute_logup_star_pushforward(kTblSize, pf_in, is_cuda_available());
            const std::vector<TableRegistration> t1_regs = {
                TableRegistration::make("m_push", {static_cast<uint32_t>(kTblSize)}),
            };
            const auto t1_lay = JointMatrixLayout::build(1U, true, t1_regs, 256ULL, b_tail, reg, false);
            const std::array<std::span<const ExtField>, 1> t1_sp = {m_push};
            const auto t1_tree = JointMasterTree::commit_ext(t1_lay, make_seed(236), t1_sp, false);

            const PcsColRef r_qpair{"q_base_p", 0U, 0U, {2U, 64U, 64U}, {1U, 2U}, false, false, false};
            const PcsColRef r_mp{"m_push", 1U, 0U, {static_cast<uint32_t>(kTblSize)}, {}, false, true, false};
            const std::array<uint32_t, 1> qlogs = {13U};

            auto run_pair = [&](bool prefer_cuda) {
                Transcript tp("LOGUP_STAR_PAIR_E2E_" + rtag);
                ProverPcsSession pp(reg, make_seed(237), prefer_cuda);
                pp.register_tree(&t0_tree, &tp);
                pp.register_tree(&t1_tree, &tp);
                const HiddenScalarRef h0 = pp.mask_scalar(v0_hat);
                const HiddenScalarRef h1 = pp.mask_scalar(v1_hat);
                tp.absorb_ext("h0", h0.shown);
                tp.absorb_ext("h1", h1.shown);
                const std::array<LogUpStarQuerySpec, 1> specs = {{
                    {
                        "q_pair",
                        {2U, 64U, 64U},
                        LookupAffineCol::from_priv_msb_pair(
                            r_qpair, Fp::one(), Fp::from_raw_unchecked(5ULL),
                            Fp::one(), Fp::from_raw_unchecked(120ULL)),
                        rp,
                        h0,
                        true,
                        h1,
                    },
                }};
                const auto star_pf = prove_logup_star("star_pair", specs, bpair, r_mp, tbl_pub, pp, tp);
                const auto pcs_pf = pp.finalize_and_prove(tp);
                BinaryWriter bw;
                star_pf.serialize(bw);
                ARCHZKP_CHECK(bw.size() == LogUpStarProof::exact_wire_bytes(qlogs, kTblLog2));

                Transcript tv("LOGUP_STAR_PAIR_E2E_" + rtag);
                VerifierPcsSession pv(reg);
                pv.register_tree(t0_tree.commitment(), &tv);
                pv.register_tree(t1_tree.commitment(), &tv);
                const HiddenScalarRef vh0{pv.alloc_mask_slots(1U), h0.shown, ExtField::one()};
                const HiddenScalarRef vh1{pv.alloc_mask_slots(1U), h1.shown, ExtField::one()};
                tv.absorb_ext("h0", vh0.shown);
                tv.absorb_ext("h1", vh1.shown);
                const std::array<LogUpStarQuerySpec, 1> vspecs = {{
                    {"q_pair", {2U, 64U, 64U}, specs[0].index_col, rp, vh0, true, vh1},
                }};
                verify_logup_star("star_pair", vspecs, bpair, r_mp, tbl_pub, star_pf, pv, tv);
                pv.finalize_and_verify(pcs_pf, tv);
                return bw.data();
            };

            const auto w_cpu = run_pair(false);
            if (is_cuda_available()) {
                const auto w_gpu = run_pair(true);
                ARCHZKP_CHECK(w_gpu == w_cpu);
            }
        }

        // --------------------------------------------------------------------
        // Part B: Public-Shape Jagged PCS Packing + JaggedReductionProof
        //         (1D non-pow2 + 2D strided K_pad x V_tok + subslice aliases +
        //          ZeroCheck routing + CPU == CUDA parity + tamper rejection!)
        // --------------------------------------------------------------------
        {
            // Table 0: 1D non-pow2 length 19 (log2=5)
            // Table 1: 2D strided 4 x 13 (padded col = 16, exact = 52, log2=6)
            // Table 2: 1D exact length 32 (log2=5), where Table 2[i] == Table 0[i] * 3 + 1 for i < 19, 0 else
            const std::vector<JaggedTableSpec> jspecs = {
                JaggedTableSpec::make(0U, "t0_nonpow2", 19ULL, 5U),
                JaggedTableSpec::make(1U, "t1_2d_strided", 4ULL * 13ULL, 6U),
                JaggedTableSpec::make(2U, "t2_linked", 32ULL, 5U),
            };
            constexpr uint64_t kData = 32ULL;
            const auto jplan = JaggedPackPlan::build(jspecs, kData);
            ARCHZKP_CHECK(jplan.total_packed_elems == 19ULL + 52ULL + 32ULL);
            ARCHZKP_CHECK(jplan.m_rows_packed == 4ULL);  // ceil(103 / 32) = 4

            const auto row_regs = build_jagged_row_block_registrations(jplan.m_rows_packed, kData);
            const auto jlay = JointMatrixLayout::build(0U, false, row_regs, kData, b_tail, reg, true, 1024ULL);
            ARCHZKP_CHECK(jlay.m_rows == jplan.m_rows_packed);

            std::vector<Fp> dense(static_cast<size_t>(jplan.m_rows_packed * kData), Fp::zero());
            // Fill Table 0 (19 elems) and Table 2 (32 elems, linked on 0..18, 0 on 19..31)
            for (size_t i = 0; i < 19; ++i) {
                const Fp x = Fp::from_raw_unchecked(i * 17ULL + 5ULL);
                dense[static_cast<size_t>(jplan.slices[0].start_offset) + i] = x;
                dense[static_cast<size_t>(jplan.slices[2].start_offset) + i] = x * Fp::from_raw_unchecked(3ULL) + Fp::one();
            }
            for (size_t i = 19; i < 32; ++i) {
                dense[static_cast<size_t>(jplan.slices[2].start_offset) + i] = Fp::one();
            }
            // Fill Table 1 (4 x 13 contiguous)
            for (size_t r = 0; r < 4; ++r) {
                for (size_t c = 0; c < 13; ++c) {
                    dense[static_cast<size_t>(jplan.slices[1].start_offset) + r * 13 + c] =
                        Fp::from_raw_unchecked(r * 101ULL + c * 7ULL + 11ULL);
                }
            }

            std::vector<std::span<const Fp>> rb_spans;
            rb_spans.reserve(row_regs.size());
            size_t roff = 0;
            for (const auto& rr : row_regs) {
                rb_spans.emplace_back(dense.data() + roff, static_cast<size_t>(rr.num_elems));
                roff += static_cast<size_t>(rr.num_elems);
            }
            const auto jtree = JointMasterTree::commit_fp(jlay, make_seed(240), rb_spans, false);

            auto setup_sink = [&](const JointMasterTree* ptree) {
                auto sink = JaggedTreeClaimSink::create(0U, jplan, ptree);
                sink.set_2d_strided(1U, 4ULL, 13ULL, 4U);  // 4 rows x 13 exact cols, padded col width 16 (log2=4)
                const uint32_t alias_1d = sink.add_subslice_alias(1U, 0ULL, 52ULL, 6U);
                const uint32_t alias_sub = sink.add_subslice_alias(2U, 8ULL, 12ULL, 4U);
                return std::tuple<JaggedTreeClaimSink, uint32_t, uint32_t>{std::move(sink), alias_1d, alias_sub};
            };

            PointwisePolyCallback rel_cb;
            rel_cb.degree = 1U;
            rel_cb.priv_degree = 1U;
            rel_cb.eval_fp = [](const Fp* p, const Fp*) -> Fp {
                return p[1] - (p[0] * Fp::from_raw_unchecked(3ULL) + Fp::one());
            };
            rel_cb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField {
                return p[1] - (p[0] * Fp::from_raw_unchecked(3ULL) + ExtField::one());
            };

            const std::array<uint32_t, 1> shp32 = {32U};
            const std::array<PcsColRef, 2> zc_cols = {{
                {"t0", 0U, 0U, {32U}, {}, false, false, false},
                {"t2", 0U, 2U, {32U}, {}, false, false, false},
            }};

            auto run_jagged = [&](bool prefer_cuda) {
                Transcript tp("JAGGED_E2E_" + rtag);
                ProverPcsSession pp(reg, make_seed(241), prefer_cuda);
                pp.register_tree(&jtree, &tp);

                auto [psink, alias_1d, alias_sub] = setup_sink(&jtree);

                // 1. Routed ZeroCheck on Table 0 (1D non-pow2=19) & Table 2 (pow2=32)
                const auto zc_out = prove_gruen_zerocheck(
                    "jg/zc", ZeroCheckMode::POINTWISE, shp32, zc_cols, {}, rel_cb,
                    pp, tp, nullptr, {}, {}, &psink);

                // 2. Direct 2D-strided claim on Table 1 (4 x 13 inside 4 x 16) + 1D alias + mid-table subslice alias
                const auto pt_2d = tp.squeeze_ext_vec("jg/pt_2d", 6U);
                const auto pt_1d = tp.squeeze_ext_vec("jg/pt_1d", 6U);
                const auto pt_sub = tp.squeeze_ext_vec("jg/pt_sub", 4U);
                const ExtField v_2d = psink.eval_logical_mle(1U, pt_2d);
                const ExtField v_1d = psink.eval_logical_mle(alias_1d, pt_1d);
                const ExtField v_sub = psink.eval_logical_mle(alias_sub, pt_sub);
                tp.absorb_ext("v_2d", v_2d);
                tp.absorb_ext("v_1d", v_1d);
                tp.absorb_ext("v_sub", v_sub);

                auto push_claim = [&](JaggedTreeClaimSink& s, uint32_t tid, std::span<const ExtField> pt, ExtField v) {
                    LinearForm cl;
                    cl.add_table_eval(0U, tid, pt, ExtField::one());
                    cl.const_term = -v;
                    ARCHZKP_CHECK(s.try_intercept_claim(cl));
                };
                push_claim(psink, 1U, pt_2d, v_2d);
                push_claim(psink, alias_1d, pt_1d, v_1d);
                push_claim(psink, alias_sub, pt_sub, v_sub);

                const auto jpf = prove_jagged_reduction("jg/reduce", psink, pp, tp);
                const auto pcs_pf = pp.finalize_and_prove(tp);

                BinaryWriter bw;
                jpf.serialize(bw);
                ARCHZKP_CHECK(bw.size() == JaggedReductionProof::exact_wire_bytes(jplan.log2_dense_domain));
                BinaryReader br(bw.data());
                const auto parsed = JaggedReductionProof::deserialize(br, jplan.log2_dense_domain);
                ARCHZKP_CHECK(br.eof());

                // Honest verify
                {
                    Transcript tv("JAGGED_E2E_" + rtag);
                    VerifierPcsSession pv(reg);
                    pv.register_tree(jtree.commitment(), &tv);
                    auto [vsink, valias_1d, valias_sub] = setup_sink(nullptr);
                    (void)verify_gruen_zerocheck(
                        "jg/zc", ZeroCheckMode::POINTWISE, shp32, zc_cols, {}, rel_cb,
                        zc_out.first, pv, tv, nullptr, {}, &vsink);
                    const auto vpt_2d = tv.squeeze_ext_vec("jg/pt_2d", 6U);
                    const auto vpt_1d = tv.squeeze_ext_vec("jg/pt_1d", 6U);
                    const auto vpt_sub = tv.squeeze_ext_vec("jg/pt_sub", 4U);
                    tv.absorb_ext("v_2d", v_2d);
                    tv.absorb_ext("v_1d", v_1d);
                    tv.absorb_ext("v_sub", v_sub);
                    push_claim(vsink, 1U, vpt_2d, v_2d);
                    push_claim(vsink, valias_1d, vpt_1d, v_1d);
                    push_claim(vsink, valias_sub, vpt_sub, v_sub);
                    verify_jagged_reduction("jg/reduce", vsink, parsed, pv, tv);
                    pv.finalize_and_verify(pcs_pf, tv);
                }

                // Tamper: mutate dense_sc_proof round poly -> rejected
                {
                    auto bad = parsed;
                    bad.dense_sc_proof.round_scalars[0] += ExtField::one();
                    ARCHZKP_CHECK(expect_throws([&]() {
                        Transcript tv("JAGGED_E2E_" + rtag);
                        VerifierPcsSession pv(reg);
                        pv.register_tree(jtree.commitment(), &tv);
                        auto [vsink, valias_1d, valias_sub] = setup_sink(nullptr);
                        (void)verify_gruen_zerocheck(
                            "jg/zc", ZeroCheckMode::POINTWISE, shp32, zc_cols, {}, rel_cb,
                            zc_out.first, pv, tv, nullptr, {}, &vsink);
                        const auto vpt_2d = tv.squeeze_ext_vec("jg/pt_2d", 6U);
                        const auto vpt_1d = tv.squeeze_ext_vec("jg/pt_1d", 6U);
                        const auto vpt_sub = tv.squeeze_ext_vec("jg/pt_sub", 4U);
                        tv.absorb_ext("v_2d", v_2d);
                        tv.absorb_ext("v_1d", v_1d);
                        tv.absorb_ext("v_sub", v_sub);
                        push_claim(vsink, 1U, vpt_2d, v_2d);
                        push_claim(vsink, valias_1d, vpt_1d, v_1d);
                        push_claim(vsink, valias_sub, vpt_sub, v_sub);
                        verify_jagged_reduction("jg/reduce", vsink, bad, pv, tv);
                        pv.finalize_and_verify(pcs_pf, tv);
                    }));
                }
                return bw.data();
            };

            const auto j_wire_cpu = run_jagged(false);
            if (is_cuda_available()) {
                const auto j_wire_gpu = run_jagged(true);
                ARCHZKP_CHECK(j_wire_gpu == j_wire_cpu);
            }
        }
    }
    std::cout << "  [OK] V2 LogUp* (1-col + 2-col pushforward) & Public-Shape Jagged PCS Reduction "
                 "(CA_D2 + JOHNSON_OOD, CPU==CUDA parity, wire round-trip & tamper rejection)\n"
              << std::flush;
}

void test_compact_iop_proof_parity() {
    const auto reg = RegimeParams::make_fast_test();
    constexpr size_t kData = 256U, kRows = 64U, kCols = 61U;
    std::vector<uint16_t> u16(15U * kData);
    std::vector<int32_t> i32(kRows * kCols);
    std::vector<Fp> fp64(32U);
    const std::array specs = {
        JaggedTableSpec::make(0U, "u16", u16.size(), 12U),
        JaggedTableSpec::make(1U, "i32", i32.size(), 12U),
        JaggedTableSpec::make(2U, "fp64", fp64.size(), 5U),
    };
    const auto plan = JaggedPackPlan::build(specs, kData);
    const auto regs = build_jagged_row_block_registrations(plan.m_rows_packed, kData);
    const auto layout = JointMatrixLayout::build(0U, false, regs, kData, 256U, reg, true, 4096U);
    std::vector<Fp> dense(layout.m_rows * layout.k_data, Fp::zero());
    for (size_t i = 0; i < u16.size(); ++i) {
        u16[i] = static_cast<uint16_t>((i * 17U) % 1021U);
        dense[plan.slices[0].start_offset + i] = Fp::from_raw_unchecked(u16[i]);
    }
    for (size_t i = 0; i < i32.size(); ++i) {
        i32[i] = static_cast<int32_t>(i % 257U) - 128;
        dense[plan.slices[1].start_offset + i] = Fp::from_signed(i32[i]);
    }
    for (size_t i = 0; i < fp64.size(); ++i) {
        fp64[i] = Fp::from_signed(-static_cast<int64_t>(i));
        dense[plan.slices[2].start_offset + i] = fp64[i];
    }

    const auto bytes = []<typename T>(const std::vector<T>& values) {
        return std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(values.data()),
                                        values.size() * sizeof(T));
    };
    using Codec = CompactFpRowSource::Codec;
    std::vector<CompactFpRowSource::Segment> segments = {
        {plan.slices[0].start_offset, u16.size(), Codec::U16, bytes(u16)},
        {plan.slices[1].start_offset, i32.size(), Codec::I32_MOD_P, bytes(i32)},
        {plan.slices[2].start_offset, fp64.size(), Codec::FP64, bytes(fp64)},
    };
    const auto source = std::make_shared<CompactFpRowSource>(
        layout.m_rows, layout.k_data, std::move(segments),
        std::vector<std::shared_ptr<const void>>{}, std::span<const Fp>(dense));
    std::vector<std::span<const Fp>> row_blocks;
    size_t offset = 0;
    for (const auto& r : regs) {
        row_blocks.push_back(std::span<const Fp>(dense).subspan(offset, r.num_elems));
        offset += r.num_elems;
    }
    const auto dense_tree = JointMasterTree::commit_fp(layout, make_seed(242), row_blocks, false);
    const auto compact_tree = JointMasterTree::commit_fp_compact(layout, make_seed(242), source, false);
    ARCHZKP_CHECK(compact_tree.commitment().root == dense_tree.commitment().root);

    auto make_sink = [&](const JointMasterTree* tree) {
        auto sink = JaggedTreeClaimSink::create(0U, plan, tree);
        sink.set_2d_strided(1U, kRows, kCols, 6U);
        (void)sink.add_subslice_alias(1U, 5U, 123U, 7U);
        return sink;
    };
    const auto compact_sink = make_sink(&compact_tree);
    const auto dense_sink = make_sink(&dense_tree);
    ARCHZKP_CHECK(compact_sink.raw_slice_fp(0U).empty() && compact_sink.raw_slice_fp(1U).empty());
    ARCHZKP_CHECK(compact_sink.raw_slice_fp(2U).data() == fp64.data());
    const auto alias = compact_sink.compact_slice_fp(3U, 7U);
    ARCHZKP_CHECK(alias.elem_offset == plan.slices[1].start_offset + 5U);
    std::array<Fp, 20> read{};
    compact_sink.read_slice_fp(3U, 3U, read);
    for (size_t i = 0; i < read.size(); ++i) {
        ARCHZKP_CHECK(read[i] == Fp::from_signed(i32[8U + i]));
    }
    const auto padded_1d = dense_sink.materialize_padded_fp(0U, 12U);
    const auto padded_2d = dense_sink.materialize_padded_fp(1U, 12U);
    ARCHZKP_CHECK(compact_sink.materialize_padded_fp(0U, 12U) == padded_1d);
    ARCHZKP_CHECK(compact_sink.materialize_padded_fp(1U, 12U) == padded_2d);
    ARCHZKP_CHECK(padded_1d.back() == Fp::zero() && padded_2d[kCols] == Fp::zero());
    ARCHZKP_CHECK(padded_2d[64U] == Fp::from_signed(i32[kCols]));

    const std::array<PcsColRef, 1> physical{{
        {"row_block", 0U, 0U, regs[0].shape, {}, false, false, false},
    }};
    std::vector<ExtField> q_row(layout.m_rows, ExtField::zero());
    const auto& block = layout.tables[0];
    for (size_t r = block.row_start; r < block.row_start + block.num_rows; ++r) {
        q_row[r] = ExtField::one();
    }
    std::vector<ExtField> q_col(kData, ExtField::one());
    LinearForm start;
    start.add_bilinear(0U, q_row, q_col, ExtField::one());
    PointwisePolyCallback sum;
    sum.degree = 1U;
    sum.priv_degree = 1U;
    sum.eval_fp = [](const Fp* p, const Fp*) { return p[0]; };
    sum.eval_ext = [](const ExtField* p, const ExtField*) { return p[0]; };
    sum.gpu_prog = {GpuPolyInst::load_priv(0U)};
    PointwisePolyCallback equal;
    equal.degree = 1U;
    equal.priv_degree = 1U;
    equal.eval_fp = [](const Fp* p, const Fp*) { return p[0] - p[1]; };
    equal.eval_ext = [](const ExtField* p, const ExtField*) { return p[0] - p[1]; };

    equal.gpu_prog = {GpuPolyInst::load_priv(0U), GpuPolyInst::load_priv(1U), GpuPolyInst::sub()};

    const std::array<PcsColRef, 2> one_d{{
        {"u16", 0U, 0U, {4096U}, {}, false, false, false},
        {"u16_virtual", 0U, 0U, {4096U}, {}, false, false, true},
    }};
    const std::array<PcsColRef, 2> two_d{{
        {"i32", 0U, 1U, {64U, 64U}, {}, false, false, false},
        {"i32_virtual", 0U, 0U, {64U, 64U}, {}, false, false, true},
    }};
    LogUpQuerySpec query;
    query.label = "compact_query";
    query.full_shape = two_d[0].full_shape;
    query.cols = {LookupAffineCol::from_priv(two_d[0])};
    query.mu_is_public = false;
    query.mu_priv = two_d[0];
    LogUpTableSpec table;
    table.label = "compact_table";
    table.full_shape = query.full_shape;
    table.cols = query.cols;
    table.mult_priv = query.mu_priv;
    const std::array queries{query};

    auto run = [&](const JointMasterTree& tree, bool prefer_cuda) {
        Transcript tp("COMPACT_IOP_PARITY");
        ProverPcsSession pp(reg, make_seed(243), prefer_cuda);
        pp.register_tree(&tree, &tp);
        auto psink = make_sink(&tree);
        const auto sum_proof = prove_gruen_zerocheck("bilinear", ZeroCheckMode::SUM,
            physical[0].full_shape, physical, {}, sum, pp, tp, &start).first;
        auto prove_padding = [&](const auto& cols, std::span<const Fp> padded) {
            std::array<VirtualExtColData, 1> input{};
            if (tree.has_compact_source()) {
                input[0].compact_fp = psink.compact_slice_fp(cols[0].table_id, 12U);
            } else {
                input[0].fp_data = padded;
            }
            return prove_gruen_zerocheck(cols[0].label, ZeroCheckMode::POINTWISE,
                cols[0].full_shape, cols, {}, equal, pp, tp, nullptr, {}, input, &psink).first;
        };
        const auto zc_1d = prove_padding(one_d, padded_1d);
        const auto zc_2d = prove_padding(two_d, padded_2d);
        const auto logup = prove_logup_gkr("compact_lookup", queries, table, pp, tp, &psink);
        const auto jagged = prove_jagged_reduction("compact_jagged", psink, pp, tp);
        const auto pcs = pp.finalize_and_prove(tp);

        Transcript tv("COMPACT_IOP_PARITY");
        VerifierPcsSession pv(reg);
        pv.register_tree(dense_tree.commitment(), &tv);
        auto vsink = make_sink(nullptr);
        (void)verify_gruen_zerocheck("bilinear", ZeroCheckMode::SUM, physical[0].full_shape,
                                    physical, {}, sum, sum_proof, pv, tv, &start);
        (void)verify_gruen_zerocheck(one_d[0].label, ZeroCheckMode::POINTWISE, one_d[0].full_shape,
                                    one_d, {}, equal, zc_1d, pv, tv, nullptr, {}, &vsink);
        (void)verify_gruen_zerocheck(two_d[0].label, ZeroCheckMode::POINTWISE, two_d[0].full_shape,
                                    two_d, {}, equal, zc_2d, pv, tv, nullptr, {}, &vsink);
        verify_logup_gkr("compact_lookup", queries, table, logup, pv, tv, &vsink);
        verify_jagged_reduction("compact_jagged", vsink, jagged, pv, tv);
        pv.finalize_and_verify(pcs, tv);
        ARCHZKP_CHECK(tp.state() == tv.state());

        BinaryWriter wire;
        sum_proof.serialize(wire);
        zc_1d.serialize(wire);
        zc_2d.serialize(wire);
        logup.serialize(wire);
        jagged.serialize(wire);
        pcs.serialize(wire);
        return wire.data();
    };

    const auto expected = run(dense_tree, false);
    ARCHZKP_CHECK(run(compact_tree, false) == expected);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        ARCHZKP_CHECK(run(dense_tree, true) == expected);
        ARCHZKP_CHECK(run(compact_tree, true) == expected);
        ARCHZKP_CHECK(compact_tree.try_promote_compact_to_device(0U));
        ARCHZKP_CHECK(run(compact_tree, true) == expected);
    }
#endif
    std::cout << "  [OK] Compact IOP, Jagged, and PCS proof parity\n";
}

void test_cuda_logup_source_admission() {
#if defined(ARCHZKP_CUDA_ENABLED)
    constexpr uint32_t ell = 12U;
    constexpr size_t n = size_t{1} << ell;
    std::vector<Fp> fp(n, Fp::from_raw_unchecked(6U));
    std::vector<ExtField> broadcast(n / 4U, ExtField::one());
    std::vector<ExtField> eq_lo(8U, ExtField::one()), eq_hi(n / 8U, ExtField::one());
    const std::array<ExtField, 3> alphas{ExtField::one(), ExtField::one(), ExtField::one()};

    cuda::GpuLogUpSegmentSource src;
    src.num_rows = n;
    src.val_cols.resize(4U);
    src.alphas = alphas;
    src.val_cols[0].bit_dep_mask = n - 1U;
    src.val_cols[0].fp_data = fp;
    src.val_cols[1].is_fp = false;
    src.val_cols[1].bit_dep_mask = n / 4U - 1U;
    src.val_cols[1].ext_data = broadcast;
    src.val_cols[2].col_mode = 1U;
    src.val_cols[2].bit_dep_mask = n - 1U;
    src.val_cols[2].kron_eq_lo = eq_lo;
    src.val_cols[2].kron_eq_hi = eq_hi;
    src.val_cols[2].kron_m_lo = 3U;
    src.val_cols[3] = src.val_cols[0];
    src.p_col.bit_dep_mask = n / 2U - 1U;
    src.p_col.fp_data = std::span<const Fp>(fp).first(n / 2U);

    auto indexes = src;
    indexes.val_cols[1].col_mode = indexes.val_cols[2].col_mode = 2U;
    const uint64_t root_bytes = cuda::cuda_logup_gkr_estimate_root_vram_bytes(src);
    const uint64_t public_bytes = (broadcast.size() + eq_lo.size() + eq_hi.size()) * sizeof(ExtField);
    ARCHZKP_CHECK(root_bytes == cuda::cuda_logup_gkr_estimate_root_vram_bytes(indexes) + public_bytes);
    const uint64_t budget = cuda::CudaLogUpGkrTree::estimate_vram_bytes(src, 0U);
    ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(src, budget) == 0U);
    ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(src, budget - public_bytes) != 0U);
    ARCHZKP_CHECK(root_bytes < budget);

    const uint64_t compacted = cuda::cuda_logup_gkr_estimate_compacted_vram_bytes(src, 0U, fp);
    ARCHZKP_CHECK(compacted < budget);
    if (is_cuda_available()) {
        cuda::ScopedGpuCompactFpCache cache;
        ARCHZKP_CHECK(cache.try_cache_compact_fp(fp, 0U));
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::estimate_vram_bytes(src, 0U) == compacted);
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(src, compacted) == 0U);
    }
    std::cout << "  [OK] Source-aware LogUp VRAM admission and prospective cache parity\n";
#endif
}

#if defined(ARCHZKP_CUDA_ENABLED)
void test_cuda_logup_vram_cap(bool expect_admitted) {
    constexpr uint32_t kEll = 13U;
    constexpr uint32_t kN = 1U << kEll;
    constexpr uint64_t kReserve = 768ULL << 20;
    std::vector<Fp> values(kN);
    for (size_t i = 0; i < values.size(); ++i) values[i] = Fp::from_raw_unchecked(i);

    cuda::GpuLogUpSegmentSource src;
    src.num_rows = kN;
    src.p_is_const_one = true;
    src.gamma = Transcript("LOGUP_CAPPED_ROOT").squeeze_ext("gamma");
    src.val_cols.resize(1);
    src.val_cols[0].bit_dep_mask = kN - 1U;
    src.val_cols[0].fp_data = values;

    ARCHZKP_CHECK(cuda::cuda_logup_gkr_estimate_root_vram_bytes(src) <= cuda::cuda_iop_effective_free_vram_bytes());
    bool pole = false;
    const auto root = cuda::cuda_logup_gkr_reduce_root_from_source(src, pole);
    ARCHZKP_CHECK(!pole);

    auto seed_oversized_arena = [] {
        constexpr uint32_t kArenaEll = 22U;
        const std::vector<ExtField> point(kArenaEll, ExtField(Fp::from_raw_unchecked(2U)));
        std::array<cuda::GpuZeroCheckColInput, 1> cols{};
        cols[0].is_gpu_eq_point = true;
        cols[0].bit_dep_mask = (1ULL << kArenaEll) - 1;
        cols[0].eq_target_point = point;
        const std::array prog{GpuPolyInst::load_pub(0U)};
        cuda::CudaZeroCheckSession zc(kArenaEll, 1U, false, {}, cols, prog, {}, 0U);
    };
    if (expect_admitted) seed_oversized_arena();
    const uint32_t rebuilt = cuda::CudaLogUpGkrTree::select_rebuilt(src, cuda::cuda_iop_effective_free_vram_bytes());
    if (expect_admitted) {
        ARCHZKP_CHECK(rebuilt == 0U);
        ARCHZKP_CHECK(cuda::cuda_query_free_vram_bytes() < kReserve);
        cuda::CudaLogUpGkrTree tree(src, "capped_source", rebuilt);
        ARCHZKP_CHECK(cuda::cuda_query_free_vram_bytes() >= kReserve);
        ARCHZKP_CHECK(tree.root_values() == root);
    } else {
        ARCHZKP_CHECK(rebuilt == UINT32_MAX);
    }

    const auto reg = RegimeParams::make_fast_test();
    const std::vector regs{TableRegistration::make("dummy", {16U})};
    const auto layout = JointMatrixLayout::build(0U, false, regs, 64U, 64U, reg, true, 4096U);
    const std::vector<Fp> dummy(16U, Fp::zero());
    const std::array<std::span<const Fp>, 1> data{dummy};
    const auto tree = JointMasterTree::commit_fp(layout, make_seed(244), data, false);
    LogUpQuerySpec query;
    query.label = "capped_query";
    query.full_shape = {kN};
    query.cols = {LookupAffineCol::from_pub(PublicCol::explicit_fp("values", {kN}, std::move(values)))};
    query.mu_pub = PublicCol::const_one(query.full_shape);
    const std::array queries{query};
    LogUpTableSpec table;
    table.label = "capped_table";
    table.full_shape = query.full_shape;
    table.cols = query.cols;
    table.mult_is_public = true;
    table.mult_pub = query.mu_pub;

    auto prove_and_verify = [&](bool prefer_cuda) {
        Transcript tp("LOGUP_CAPPED_PARITY"), tv("LOGUP_CAPPED_PARITY");
        ProverPcsSession pp(reg, make_seed(245), prefer_cuda);
        pp.register_tree(&tree, &tp);
        const auto proof = prove_logup_gkr("capped", queries, table, pp, tp);
        const auto pcs = pp.finalize_and_prove(tp);
        VerifierPcsSession pv(reg);
        pv.register_tree(tree.commitment(), &tv);
        verify_logup_gkr("capped", queries, table, proof, pv, tv);
        pv.finalize_and_verify(pcs, tv);
        ARCHZKP_CHECK(tp.state() == tv.state());
        BinaryWriter wire;
        proof.serialize(wire);
        pcs.serialize(wire);
        return wire.data();
    };
    const auto cpu_wire = prove_and_verify(false);
    if (expect_admitted) seed_oversized_arena();
    ARCHZKP_CHECK(prove_and_verify(true) == cpu_wire);
}

void test_cuda_jagged_vram_cap() {
    const cuda::GpuJaggedWeightPlan plan;
    for (uint32_t ell : {33U, 34U, 35U}) {
        const size_t n = size_t(1) << ell;
        const CompactFpRowSource compact(1U, n, {});
        auto session = cuda::CudaJaggedReductionSession::try_create(compact, n, ell, plan);
        ARCHZKP_CHECK(session != nullptr);
        ARCHZKP_CHECK(session->stream_rounds() == ell - 26U);
    }
}
#endif

void test_cuda_rebuilt_gkr_and_streaming_jagged_parity() {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (!is_cuda_available()) {
        std::cout << "  [SKIP] CUDA rebuilt-GKR & streaming-Jagged parity (no GPU)\n" << std::flush;
        return;
    }

    // ------------------------------------------------------------------------
    // Part 1: CudaLogUpGkrTree bit-exact CPU == CUDA parity for rebuilt = 0, 1, 2
    //         across Unit-Fp (with jagged valid_len), MSB-paired Unit-Fp, and
    //         General multi-column non-unit-p table!
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kEll = 12U;
        constexpr size_t kN = size_t(1) << kEll;  // 4096 rows
        constexpr size_t kHalf = kN >> 1;         // 2048 rows
        Transcript rng("TEST_REBUILT_GKR_PARITY");
        const ExtField gamma = rng.squeeze_ext("gamma");
        const ExtField alpha1 = rng.squeeze_ext("alpha1");

        auto verify_gkr_case = [&](std::string_view tag,
                                   const cuda::GpuLogUpSegmentSource& src,
                                   const std::vector<ExtField>& leaf_p,
                                   const std::vector<ExtField>& leaf_q) {
            ARCHZKP_CHECK(leaf_p.size() == kN && leaf_q.size() == kN);
            // Build exact CPU reference binary fraction tree layers[0 .. kEll]
            std::vector<std::vector<ExtField>> lp(kEll + 1U), lq(kEll + 1U);
            lp[kEll] = leaf_p;
            lq[kEll] = leaf_q;
            for (int lv = static_cast<int>(kEll) - 1; lv >= 0; --lv) {
                const size_t len = size_t(1) << static_cast<uint32_t>(lv);
                lp[static_cast<size_t>(lv)].resize(len);
                lq[static_cast<size_t>(lv)].resize(len);
                for (size_t i = 0; i < len; ++i) {
                    const ExtField p0 = lp[static_cast<size_t>(lv + 1)][i];
                    const ExtField q0 = lq[static_cast<size_t>(lv + 1)][i];
                    const ExtField p1 = lp[static_cast<size_t>(lv + 1)][i + len];
                    const ExtField q1 = lq[static_cast<size_t>(lv + 1)][i + len];
                    lp[static_cast<size_t>(lv)][i] = p0 * q1 + p1 * q0;
                    lq[static_cast<size_t>(lv)][i] = q0 * q1;
                }
            }
            const std::pair<ExtField, ExtField> cpu_root = {lp[0][0], lq[0][0]};

            // Pre-generate deterministic per-layer (r_cur, lam_k, gammas) and CPU reference evals/endpoints
            std::vector<std::vector<ExtField>> layer_tau(kEll), layer_gammas(kEll);
            std::vector<ExtField> layer_lam(kEll);
            std::vector<std::vector<std::array<ExtField, 3>>> cpu_evals(kEll);
            std::vector<std::array<ExtField, 4>> cpu_ends(kEll);
            for (uint32_t k = 1U; k < kEll; ++k) {
                const std::string pfx = std::string(tag) + "_k" + std::to_string(k);
                layer_tau[k] = rng.squeeze_ext_vec(pfx + "/tau", k);
                layer_lam[k] = rng.squeeze_ext(pfx + "/lam");
                layer_gammas[k] = rng.squeeze_ext_vec(pfx + "/gam", k);

                const size_t half = size_t(1) << k;
                std::vector<ExtField> p0(lp[k + 1U].begin(), lp[k + 1U].begin() + static_cast<ptrdiff_t>(half));
                std::vector<ExtField> q0(lq[k + 1U].begin(), lq[k + 1U].begin() + static_cast<ptrdiff_t>(half));
                std::vector<ExtField> p1(lp[k + 1U].begin() + static_cast<ptrdiff_t>(half), lp[k + 1U].end());
                std::vector<ExtField> q1(lq[k + 1U].begin() + static_cast<ptrdiff_t>(half), lq[k + 1U].end());
                cpu_evals[k].resize(k);
                for (uint32_t r = 0U; r < k; ++r) {
                    const uint32_t rem = k - 1U - r;
                    const size_t pairs = size_t(1) << rem;
                    const auto eq_tbl = build_eq_table(std::span<const ExtField>(layer_tau[k]).subspan(r + 1U, rem));
                    ExtField f0 = ExtField::zero(), f1 = ExtField::zero(), f2 = ExtField::zero();
                    for (size_t i = 0; i < pairs; ++i) {
                        const ExtField w = eq_tbl[i];
                        const ExtField p0_0 = p0[2 * i], p0_1 = p0[2 * i + 1];
                        const ExtField q0_0 = q0[2 * i], q0_1 = q0[2 * i + 1];
                        const ExtField p1_0 = p1[2 * i], p1_1 = p1[2 * i + 1];
                        const ExtField q1_0 = q1[2 * i], q1_1 = q1[2 * i + 1];
                        const ExtField t0 = p0_0 + layer_lam[k] * q0_0;
                        const ExtField t1 = p0_1 + layer_lam[k] * q0_1;
                        const ExtField t2 = (t1 + t1) - t0;
                        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                        const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
                        f0 += w * (t0 * q1_0 + p1_0 * q0_0);
                        f1 += w * (t1 * q1_1 + p1_1 * q0_1);
                        f2 += w * (t2 * q1_2 + p1_2 * q0_2);
                    }
                    cpu_evals[k][r] = {f0, f1, f2};
                    const ExtField gr = layer_gammas[k][r];
                    for (size_t i = 0; i < pairs; ++i) {
                        p0[i] = p0[2 * i] + gr * (p0[2 * i + 1] - p0[2 * i]);
                        q0[i] = q0[2 * i] + gr * (q0[2 * i + 1] - q0[2 * i]);
                        p1[i] = p1[2 * i] + gr * (p1[2 * i + 1] - p1[2 * i]);
                        q1[i] = q1[2 * i] + gr * (q1[2 * i + 1] - q1[2 * i]);
                    }
                    p0.resize(pairs);
                    q0.resize(pairs);
                    p1.resize(pairs);
                    q1.resize(pairs);
                }
                cpu_ends[k] = {p0[0], q0[0], p1[0], q1[0]};
            }

            // Test rebuilt = 0..5 (including ell=33..34 H100 rebuilt=4,5 paths) against exact CPU reference!
            for (uint32_t rb = 0U; rb <= cuda::CudaLogUpGkrTree::kMaxRebuilt; ++rb) {
                cuda::CudaLogUpGkrTree tree(src, tag, rb);
                ARCHZKP_CHECK(tree.ell() == kEll);
                ARCHZKP_CHECK(tree.rebuilt() == rb);
                ARCHZKP_CHECK(tree.slab_max_layer() == kEll - 1U - rb);
                ARCHZKP_CHECK(tree.root_values() == cpu_root);

                for (uint32_t k = 1U; k < kEll; ++k) {
                    tree.begin_layer_with_tau(k, layer_tau[k]);
                    for (uint32_t r = 0U; r < k; ++r) {
                        std::array<ExtField, 3> ev_gpu{};
                        tree.eval_layer_round_gpu_eq(r, layer_lam[k], ev_gpu);
                        ARCHZKP_CHECK(ev_gpu == cpu_evals[k][r]);
                        tree.fold_layer_round(r, layer_gammas[k][r]);
                    }
                    const auto end_gpu = tree.finish_layer();
                    ARCHZKP_CHECK(end_gpu == cpu_ends[k]);
                }

                // Also verify download_active_layer CPU-tail handoff on bottom layer k = kEll - 1!
                const uint32_t kb = kEll - 1U;
                tree.begin_layer_with_tau(kb, layer_tau[kb]);
                const uint32_t r_ho = std::max(kb - 4U, tree.active_stream_rounds());
                for (uint32_t r = 0U; r < r_ho; ++r) {
                    std::array<ExtField, 3> ev_gpu{};
                    tree.eval_layer_round_gpu_eq(r, layer_lam[kb], ev_gpu);
                    ARCHZKP_CHECK(ev_gpu == cpu_evals[kb][r]);
                    tree.fold_layer_round(r, layer_gammas[kb][r]);
                }
                std::vector<ExtField> tp0, tq0, tp1, tq1;
                tree.download_active_layer(tp0, tq0, tp1, tq1);
                for (uint32_t r = r_ho; r < kb; ++r) {
                    const uint32_t rem = kb - 1U - r;
                    const size_t pairs = size_t(1) << rem;
                    const auto eq_tbl = build_eq_table(std::span<const ExtField>(layer_tau[kb]).subspan(r + 1U, rem));
                    ExtField f0 = ExtField::zero(), f1 = ExtField::zero(), f2 = ExtField::zero();
                    for (size_t i = 0; i < pairs; ++i) {
                        const ExtField w = eq_tbl[i];
                        const ExtField t0 = tp0[2 * i] + layer_lam[kb] * tq0[2 * i];
                        const ExtField t1 = tp0[2 * i + 1] + layer_lam[kb] * tq0[2 * i + 1];
                        const ExtField t2 = (t1 + t1) - t0;
                        const ExtField q0_2 = (tq0[2 * i + 1] + tq0[2 * i + 1]) - tq0[2 * i];
                        const ExtField q1_2 = (tq1[2 * i + 1] + tq1[2 * i + 1]) - tq1[2 * i];
                        const ExtField p1_2 = (tp1[2 * i + 1] + tp1[2 * i + 1]) - tp1[2 * i];
                        f0 += w * (t0 * tq1[2 * i] + tp1[2 * i] * tq0[2 * i]);
                        f1 += w * (t1 * tq1[2 * i + 1] + tp1[2 * i + 1] * tq0[2 * i + 1]);
                        f2 += w * (t2 * q1_2 + p1_2 * q0_2);
                    }
                    const std::array<ExtField, 3> ev_tail = {f0, f1, f2};
                    ARCHZKP_CHECK(ev_tail == cpu_evals[kb][r]);
                    const ExtField gr = layer_gammas[kb][r];
                    for (size_t i = 0; i < pairs; ++i) {
                        tp0[i] = tp0[2 * i] + gr * (tp0[2 * i + 1] - tp0[2 * i]);
                        tq0[i] = tq0[2 * i] + gr * (tq0[2 * i + 1] - tq0[2 * i]);
                        tp1[i] = tp1[2 * i] + gr * (tp1[2 * i + 1] - tp1[2 * i]);
                        tq1[i] = tq1[2 * i] + gr * (tq1[2 * i + 1] - tq1[2 * i]);
                    }
                }
                const std::array<ExtField, 4> end_tail = {tp0[0], tq0[0], tp1[0], tq1[0]};
                ARCHZKP_CHECK(end_tail == cpu_ends[kb]);
            }
        };

        // Case 1a: Unit-Fp query with jagged non-pow2 valid_len (3713 < 4096)
        {
            constexpr size_t kValid = 3713ULL;
            std::vector<Fp> col_fp(kValid);
            for (size_t i = 0; i < kValid; ++i) {
                col_fp[i] = Fp::from_raw_unchecked((i * 7919ULL + 12345ULL) % 65536ULL);
            }
            const Fp scale = Fp::from_raw_unchecked(3ULL);
            const Fp shift = Fp::from_raw_unchecked(17ULL);
            std::vector<ExtField> lp(kN, ExtField::one()), lq(kN);
            for (size_t i = 0; i < kN; ++i) {
                const Fp raw = (i < kValid) ? col_fp[i] : Fp::zero();
                lq[i] = gamma - ExtField(raw * scale + shift);
            }
            cuda::GpuLogUpColSource c0{};
            c0.is_fp = true;
            c0.bit_dep_mask = (1ULL << kEll) - 1ULL;
            c0.scale = scale;
            c0.shift = shift;
            c0.fp_data = col_fp;
            cuda::GpuLogUpSegmentSource src{};
            src.num_rows = kN;
            src.negate_p = false;
            src.p_is_const_one = true;
            src.val_cols = {c0};
            src.gamma = gamma;
            verify_gkr_case("unit_fp_jagged", src, lp, lq);
        }

        // Case 1b: MSB-paired Unit-Fp query (has_msb_pair = 1, valid_len = 1919 < 2048)
        {
            constexpr size_t kValidHalf = 1919ULL;
            std::vector<Fp> half_fp(kValidHalf);
            for (size_t i = 0; i < kValidHalf; ++i) {
                half_fp[i] = Fp::from_raw_unchecked((i * 3571ULL + 91ULL) % 65536ULL);
            }
            const Fp sc0 = Fp::from_raw_unchecked(2ULL);
            const Fp sh0 = Fp::from_raw_unchecked(11ULL);
            const Fp sc1 = Fp::from_raw_unchecked(5ULL);
            const Fp sh1 = Fp::from_raw_unchecked(97ULL);
            std::vector<ExtField> lp(kN, ExtField::one()), lq(kN);
            for (size_t i = 0; i < kN; ++i) {
                const bool hi = (i >= kHalf);
                const size_t idx = hi ? (i - kHalf) : i;
                const Fp raw = (idx < kValidHalf) ? half_fp[idx] : Fp::zero();
                const Fp v = hi ? (raw * sc1 + sh1) : (raw * sc0 + sh0);
                lq[i] = gamma - ExtField(v);
            }
            cuda::GpuLogUpColSource c0{};
            c0.is_fp = true;
            c0.bit_dep_mask = (1ULL << (kEll - 1U)) - 1ULL;
            c0.scale = sc0;
            c0.shift = sh0;
            c0.has_msb_pair = 1U;
            c0.pair_scale = sc1;
            c0.pair_shift = sh1;
            c0.fp_data = half_fp;
            cuda::GpuLogUpSegmentSource src{};
            src.num_rows = kN;
            src.negate_p = false;
            src.p_is_const_one = true;
            src.val_cols = {c0};
            src.gamma = gamma;
            verify_gkr_case("unit_fp_msb_pair", src, lp, lq);
        }

        // Case 1c: General multi-column non-unit-p table (negate_p = true, 1 Fp col + 1 Ext col)
        {
            std::vector<Fp> mult_fp(kN), v0_fp(kN);
            std::vector<ExtField> v1_ext(kN);
            for (size_t i = 0; i < kN; ++i) {
                mult_fp[i] = Fp::from_raw_unchecked((i * 19ULL + 3ULL) % 1024ULL);
                v0_fp[i] = Fp::from_raw_unchecked((i * 101ULL + 7ULL) % 65536ULL);
                v1_ext[i] = ExtField(Fp::from_raw_unchecked(i * 13ULL + 1ULL),
                                     Fp::from_raw_unchecked(i * 29ULL + 5ULL),
                                     Fp::from_raw_unchecked(i * 43ULL + 9ULL));
            }
            const std::array<ExtField, 1> alphas = {alpha1};
            std::vector<ExtField> lp(kN), lq(kN);
            for (size_t i = 0; i < kN; ++i) {
                lp[i] = -ExtField(mult_fp[i]);
                lq[i] = gamma - (ExtField(v0_fp[i]) + alpha1 * v1_ext[i]);
            }
            cuda::GpuLogUpColSource pc{};
            pc.is_fp = true;
            pc.bit_dep_mask = (1ULL << kEll) - 1ULL;
            pc.fp_data = mult_fp;
            cuda::GpuLogUpColSource c0{};
            c0.is_fp = true;
            c0.bit_dep_mask = (1ULL << kEll) - 1ULL;
            c0.fp_data = v0_fp;
            cuda::GpuLogUpColSource c1{};
            c1.is_fp = false;
            c1.bit_dep_mask = (1ULL << kEll) - 1ULL;
            c1.ext_data = v1_ext;
            cuda::GpuLogUpSegmentSource src{};
            src.num_rows = kN;
            src.negate_p = true;
            src.p_is_const_one = false;
            src.p_col = pc;
            src.val_cols = {c0, c1};
            src.alphas = alphas;
            src.gamma = gamma;
            verify_gkr_case("general_multi_col", src, lp, lq);
        }

        // Verify 8B ell = 33..34 VRAM budget selection for rebuilt = 4, 5
        {
            const uint64_t v33_rb4 = cuda::CudaLogUpGkrTree::estimate_vram_bytes(33U, true, 4U);
            const uint64_t v33_rb5 = cuda::CudaLogUpGkrTree::estimate_vram_bytes(33U, true, 5U);
            const uint64_t v34_rb5 = cuda::CudaLogUpGkrTree::estimate_vram_bytes(34U, true, 5U);
            ARCHZKP_CHECK(v33_rb4 <= (26ULL << 30));
            ARCHZKP_CHECK(v33_rb5 <= (14ULL << 30));
            ARCHZKP_CHECK(v34_rb5 <= (26ULL << 30));
            ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(33U, true, 26ULL << 30) == 4U);
            ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(33U, true, 14ULL << 30) == 5U);
            ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(34U, true, 26ULL << 30) == 5U);
        }
    }

    // ------------------------------------------------------------------------
    // Part 2: CudaJaggedReductionSession bit-exact CPU == CUDA parity for
    //         forced_stream_rounds through the planner limit with resident,
    //         streamed, and compact D_fp, non-pow2 n_pack, and 1D & 2D terms.
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kEll = 13U;
        constexpr size_t kNPack = 5137ULL;  // Five full stripes and a 17-element tail when forced.
        Transcript rng("TEST_STREAM_JAGGED_PARITY");

        using Codec = CompactFpRowSource::Codec;
        std::vector<Fp> d_dense(kNPack, Fp::zero());
        std::vector<CompactFpRowSource::Segment> segments;
        auto add_segment = [&]<typename T>(size_t begin, Codec codec, const std::vector<T>& values) {
            const auto bytes = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(values.data()),
                                                        values.size() * sizeof(T));
            segments.push_back({begin, values.size(), codec, bytes});
            for (size_t i = 0; i < values.size(); ++i) {
                if constexpr (std::is_same_v<T, Fp>) {
                    d_dense[begin + i] = values[i];
                } else {
                    d_dense[begin + i] = Fp::from_signed(values[i]);
                }
            }
        };
        std::vector<Fp> fp64a(255U, Fp::from_signed(-7));
        fp64a[1] = Fp::from_signed(-11);
        const std::vector<uint8_t> u8(1033U - 255U, 211U);
        const std::vector<uint16_t> u16(1501U - 1041U, 63734U);
        std::vector<int32_t> i32(2309U - 1501U);
        for (size_t i = 0; i < i32.size(); ++i) {
            i32[i] = i % 2 == 0 ? INT32_MIN + static_cast<int32_t>(i) : INT32_MAX - static_cast<int32_t>(i);
        }
        const std::vector<uint32_t> u32(3305U - 2309U, UINT32_MAX - 17U);
        std::vector<Fp> fp64b(kNPack - 3425U);
        for (size_t i = 0; i < fp64b.size(); ++i) {
            fp64b[i] = Fp::from_signed(-static_cast<int64_t>(i * 2654435761ULL + 17ULL));
        }
        add_segment(0U, Codec::FP64, fp64a);
        add_segment(255U, Codec::U8, u8);
        add_segment(1041U, Codec::U16, u16);  // Gap at [1033, 1041).
        add_segment(1501U, Codec::I32_MOD_P, i32);
        add_segment(2309U, Codec::U32, u32);
        segments.push_back({3305U, 120U, Codec::IMPLICIT_ZERO, {}});
        add_segment(3425U, Codec::FP64, fp64b);

        cuda::GpuJaggedWeightPlan plan;
        auto push_eq = [&](const std::vector<ExtField>& v) -> uint64_t {
            const uint64_t off = static_cast<uint64_t>(plan.eq_slab.size());
            plan.eq_slab.insert(plan.eq_slab.end(), v.begin(), v.end());
            return off;
        };

        // Term 1D-A: [0 .. 1973) (crosses chunk 0 -> chunk 1 boundary!)
        const auto pt_1a = rng.squeeze_ext_vec("t1a", 11U);
        const ExtField sc_1a = rng.squeeze_ext("sc_1a");
        {
            auto eq_lo = build_eq_table(std::span<const ExtField>(pt_1a).subspan(0, 5U));
            const auto eq_hi = build_eq_table(std::span<const ExtField>(pt_1a).subspan(5U, 6U));
            for (auto& e : eq_lo) e *= sc_1a;
            cuda::GpuJaggedTerm1D t{};
            t.start_offset = 0ULL;
            t.len = 1973ULL;
            t.eq_lo_off = push_eq(eq_lo);
            t.eq_hi_off = push_eq(eq_hi);
            t.lo_mask = (1ULL << 5U) - 1ULL;
            t.m_lo = 5U;
            plan.terms_1d.push_back(t);
        }

        // Term 2D: 17 rows x 137 cols (padded col = 256) starting at offset 1973 -> [1973 .. 4302)
        const auto pt_2d_r = rng.squeeze_ext_vec("t2d_r", 5U);
        const auto pt_2d_c = rng.squeeze_ext_vec("t2d_c", 8U);
        const ExtField sc_2d = rng.squeeze_ext("sc_2d");
        {
            auto eq_rows = build_eq_table(pt_2d_r);
            for (auto& e : eq_rows) e *= sc_2d;
            const auto eq_clo = build_eq_table(std::span<const ExtField>(pt_2d_c).subspan(0, 4U));
            const auto eq_chi = build_eq_table(std::span<const ExtField>(pt_2d_c).subspan(4U, 4U));
            cuda::GpuJaggedTerm2D t{};
            t.start_offset = 1973ULL;
            t.num_rows_2d = 17ULL;
            t.row_len_2d = 137ULL;
            t.eq_rows_off = push_eq(eq_rows);
            t.eq_clo_off = push_eq(eq_clo);
            t.eq_chi_off = push_eq(eq_chi);
            t.clo_mask = (1ULL << 4U) - 1ULL;
            t.m_lo = 4U;
            plan.terms_2d.push_back(t);
        }

        // Term 1D-B: [4302 .. 5137) (len = 835, reaches partial 17-elem tail!)
        const auto pt_1b = rng.squeeze_ext_vec("t1b", 10U);
        const ExtField sc_1b = rng.squeeze_ext("sc_1b");
        {
            auto eq_lo = build_eq_table(std::span<const ExtField>(pt_1b).subspan(0, 5U));
            const auto eq_hi = build_eq_table(std::span<const ExtField>(pt_1b).subspan(5U, 5U));
            for (auto& e : eq_lo) e *= sc_1b;
            cuda::GpuJaggedTerm1D t{};
            t.start_offset = 4302ULL;
            t.len = kNPack - 4302ULL;
            t.eq_lo_off = push_eq(eq_lo);
            t.eq_hi_off = push_eq(eq_hi);
            t.lo_mask = (1ULL << 5U) - 1ULL;
            t.m_lo = 5U;
            plan.terms_1d.push_back(t);
        }

        // Exact CPU reference W_full[0 .. kNPack - 1]
        std::vector<ExtField> w_ref(kNPack, ExtField::zero());
        for (const auto& t : plan.terms_1d) {
            for (uint64_t u = 0ULL; u < t.len; ++u) {
                w_ref[static_cast<size_t>(t.start_offset + u)] +=
                    plan.eq_slab[static_cast<size_t>(t.eq_lo_off + (u & t.lo_mask))] *
                    plan.eq_slab[static_cast<size_t>(t.eq_hi_off + (u >> t.m_lo))];
            }
        }
        for (const auto& t : plan.terms_2d) {
            for (uint64_t r = 0ULL; r < t.num_rows_2d; ++r) {
                const ExtField rs = plan.eq_slab[static_cast<size_t>(t.eq_rows_off + r)];
                for (uint64_t c = 0ULL; c < t.row_len_2d; ++c) {
                    const ExtField cw =
                        plan.eq_slab[static_cast<size_t>(t.eq_clo_off + (c & t.clo_mask))] *
                        plan.eq_slab[static_cast<size_t>(t.eq_chi_off + (c >> t.m_lo))];
                    w_ref[static_cast<size_t>(t.start_offset + r * t.row_len_2d + c)] += rs * cw;
                }
            }
        }

        // Exact CPU reference SumCheck over kEll rounds
        const auto gammas = rng.squeeze_ext_vec("jag_gammas", kEll);
        std::vector<ExtField> d_cur(kNPack), w_cur = w_ref;
        for (size_t i = 0; i < kNPack; ++i) d_cur[i] = ExtField(d_dense[i]);
        std::vector<std::array<ExtField, 3>> cpu_evals(kEll);
        for (uint32_t r = 0U; r < kEll; ++r) {
            const size_t len = d_cur.size();
            const size_t pairs = (len + 1ULL) >> 1;
            ExtField f0 = ExtField::zero(), f1 = ExtField::zero(), f2 = ExtField::zero();
            for (size_t i = 0; i < pairs; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const ExtField d0 = d_cur[i0];
                const ExtField d1 = (i1 < len) ? d_cur[i1] : ExtField::zero();
                const ExtField d2 = (d1 + d1) - d0;
                const ExtField w0 = w_cur[i0];
                const ExtField w1 = (i1 < len) ? w_cur[i1] : ExtField::zero();
                const ExtField w2 = (w1 + w1) - w0;
                f0 += d0 * w0;
                f1 += d1 * w1;
                f2 += d2 * w2;
            }
            cpu_evals[r] = {f0, f1, f2};
            std::vector<ExtField> nd(pairs), nw(pairs);
            const ExtField gr = gammas[r];
            for (size_t i = 0; i < pairs; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const ExtField d0 = d_cur[i0];
                const ExtField d1 = (i1 < len) ? d_cur[i1] : ExtField::zero();
                const ExtField w0 = w_cur[i0];
                const ExtField w1 = (i1 < len) ? w_cur[i1] : ExtField::zero();
                nd[i] = d0 + gr * (d1 - d0);
                nw[i] = w0 + gr * (w1 - w0);
            }
            d_cur = std::move(nd);
            w_cur = std::move(nw);
        }
        ARCHZKP_CHECK(d_cur.size() == 1ULL && w_cur.size() == 1ULL);
        const std::pair<ExtField, ExtField> cpu_end = {d_cur[0], w_cur[0]};

        auto check_jagged_session = [&](cuda::CudaJaggedReductionSession& session) {
            for (uint32_t r = 0U; r < kEll; ++r) {
                std::array<ExtField, 3> ev_gpu{};
                session.eval_round(r, ev_gpu);
                ARCHZKP_CHECK(ev_gpu == cpu_evals[r]);
                session.fold_round(r, gammas[r]);
            }
            ARCHZKP_CHECK(session.fetch_endpoints() == cpu_end);
        };
        auto run_gpu_jagged = [&](uint32_t forced_rs, bool force_stream_d) {
            ARCHZKP_CHECK(cuda::CudaJaggedReductionSession::can_fit_vram(
                kNPack, kEll, plan.eq_slab.size(), d_dense.data()));
            cuda::CudaJaggedReductionSession session(d_dense, kEll, plan, forced_rs, force_stream_d);
            if (forced_rs > 0U) {
                ARCHZKP_CHECK(session.stream_rounds() == forced_rs);
            }
            check_jagged_session(session);
        };
        {
            auto check_compact = [&](const CompactFpRowSource& compact, uint32_t stream_rounds) {
                auto session = cuda::CudaJaggedReductionSession::try_create(compact, kNPack, kEll, plan, stream_rounds);
                ARCHZKP_CHECK(session != nullptr && session->stream_rounds() == stream_rounds);
                check_jagged_session(*session);
            };
            const size_t domain = size_t(1) << kEll;
            CompactFpRowSource host(1U, domain, segments);
            check_compact(host, 3U);
            ARCHZKP_CHECK(host.try_promote_compact_to_device(0U));
            {
                auto session = cuda::CudaJaggedReductionSession::try_create(host, kNPack, kEll, plan, 1U);
                ARCHZKP_CHECK(session != nullptr && session->stream_rounds() == 1U);
                host.release_device_segments();
                ARCHZKP_CHECK(!host.has_device_segments());
                check_jagged_session(*session);
            }
            ARCHZKP_CHECK(host.try_promote_compact_to_device(0U));
            std::vector<CompactFpRowSource::Segment> device_segments;
            {
                const auto read = host.lock_device_segments_in_range(0U, kNPack);
                const auto promoted = read.segments();
                device_segments.assign(promoted.begin(), promoted.end());
            }
            for (auto& seg : device_segments) {
                ARCHZKP_CHECK(seg.device_bytes != nullptr || seg.codec == Codec::IMPLICIT_ZERO);
                seg.bytes = {};
            }
            const CompactFpRowSource device(1U, domain, device_segments);
            check_compact(device, 1U);
            check_compact(device, 4U);
            {
                auto session = cuda::CudaJaggedReductionSession::try_create(device, 2U, 1U, plan);
                ARCHZKP_CHECK(session != nullptr);
                const ExtField d0(d_dense[0]), d1(d_dense[1]);
                const ExtField w0 = w_ref[0], w1 = w_ref[1];
                const std::array expected{d0 * w0, d1 * w1, (d1 + d1 - d0) * (w1 + w1 - w0)};
                std::array<ExtField, 3> evals{};
                session->eval_round(0U, evals);
                ARCHZKP_CHECK(evals == expected);
                session->fold_round(0U, gammas[0]);
                const std::pair endpoints{d0 + gammas[0] * (d1 - d0), w0 + gammas[0] * (w1 - w0)};
                ARCHZKP_CHECK(session->fetch_endpoints() == endpoints);
            }
            device_segments[3] = segments[3];
            const CompactFpRowSource mixed(1U, domain, std::move(device_segments));
            check_compact(mixed, 4U);
        }

        // Uncached D_fp: auto (single_chunk), plus forced resident and streamed plans.
        run_gpu_jagged(0U, false);
        for (uint32_t rs = 1U; rs <= cuda::CudaJaggedReductionSession::kMaxStreamRounds; ++rs) {
            run_gpu_jagged(rs, false);
            run_gpu_jagged(rs, true);
        }

        // Zero-copy cached D_fp via ScopedGpuTreeDataCache for every supported replay count.
        {
            cuda::ScopedGpuTreeDataCache cache;
            ARCHZKP_CHECK(cache.try_cache_fp(d_dense, 0ULL));
            for (uint32_t rs = 1U; rs <= cuda::CudaJaggedReductionSession::kMaxStreamRounds; ++rs) {
                run_gpu_jagged(rs, false);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 3: CudaZeroCheckSession multi-round strip-streaming bit-exact
    //         CPU == CUDA parity for stream_rounds = 0, 1, 2, 4, 5, 6
    //         (covering pure-Fp / Horner-Fp fast path, broadcast masks,
    //         mixed Fp + Ext + gpu_eq + cached columns, EQ + SUM modes,
    //         CPU-tail download handoff, and 8B ell=33 VRAM budgeting)!
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kEll = 12U;
        constexpr size_t kN = size_t(1) << kEll;
        Transcript rng("TEST_STREAM_ZC_PARITY");

        auto compact_bits = [](size_t idx, uint64_t mask) -> size_t {
            size_t out = 0ULL;
            uint32_t out_b = 0U;
            for (uint32_t bit = 0U; bit < 64U; ++bit) {
                if (((mask >> bit) & 1ULL) != 0ULL) {
                    out |= ((idx >> bit) & 1ULL) << out_b;
                    ++out_b;
                }
            }
            return out;
        };
        auto popcnt64 = [](uint64_t x) -> uint32_t {
            uint32_t n = 0U;
            while (x != 0ULL) {
                x &= (x - 1ULL);
                ++n;
            }
            return n;
        };

        auto run_zc_parity_case = [&](std::string_view tag,
                                      bool is_eq_mode,
                                      uint32_t degree,
                                      std::span<const cuda::GpuZeroCheckColInput> priv_in,
                                      std::span<const cuda::GpuZeroCheckColInput> pub_in,
                                      std::span<const GpuPolyInst> prog,
                                      const std::function<ExtField(const ExtField*, const ExtField*)>& eval_fn) {
            const auto tau = is_eq_mode ? rng.squeeze_ext_vec(std::string(tag) + "/tau", kEll)
                                        : std::vector<ExtField>{};
            const auto gammas = rng.squeeze_ext_vec(std::string(tag) + "/gam", kEll);

            // Build exact full-domain CPU reference columns
            auto expand_col = [&](const cuda::GpuZeroCheckColInput& c) -> std::vector<ExtField> {
                std::vector<ExtField> src_ext;
                if (c.is_gpu_eq_point) {
                    src_ext = build_eq_table(c.eq_target_point);
                } else if (c.is_fp) {
                    src_ext.resize(c.fp_data.size());
                    for (size_t i = 0; i < c.fp_data.size(); ++i) src_ext[i] = ExtField(c.fp_data[i]);
                } else {
                    src_ext.assign(c.ext_data.begin(), c.ext_data.end());
                }
                std::vector<ExtField> full(kN);
                for (size_t i = 0; i < kN; ++i) {
                    full[i] = src_ext[compact_bits(i, c.bit_dep_mask)];
                }
                return full;
            };

            std::vector<std::vector<ExtField>> cpu_priv(priv_in.size()), cpu_pub(pub_in.size());
            for (size_t c = 0; c < priv_in.size(); ++c) cpu_priv[c] = expand_col(priv_in[c]);
            for (size_t c = 0; c < pub_in.size(); ++c) cpu_pub[c] = expand_col(pub_in[c]);

            std::vector<std::array<ExtField, 4>> cpu_evals(kEll);
            for (uint32_t r = 0U; r < kEll; ++r) {
                const uint32_t rem = kEll - 1U - r;
                const size_t pairs = size_t(1) << rem;
                const std::vector<ExtField> eq_tbl =
                    is_eq_mode ? build_eq_table(std::span<const ExtField>(tau).subspan(r + 1U, rem))
                               : std::vector<ExtField>{};
                std::array<ExtField, 4> acc = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
                std::vector<ExtField> pv(priv_in.size()), bv(pub_in.size());
                for (size_t i = 0; i < pairs; ++i) {
                    const ExtField w = is_eq_mode ? eq_tbl[i] : ExtField::one();
                    for (uint32_t k = 0U; k <= degree; ++k) {
                        const Fp kf = Fp::from_raw_unchecked(k);
                        for (size_t c = 0; c < priv_in.size(); ++c) {
                            const ExtField v0 = cpu_priv[c][2 * i];
                            const ExtField v1 = cpu_priv[c][2 * i + 1];
                            pv[c] = v0 + (v1 - v0) * kf;
                        }
                        for (size_t c = 0; c < pub_in.size(); ++c) {
                            const ExtField v0 = cpu_pub[c][2 * i];
                            const ExtField v1 = cpu_pub[c][2 * i + 1];
                            bv[c] = v0 + (v1 - v0) * kf;
                        }
                        acc[k] += w * eval_fn(pv.data(), bv.data());
                    }
                }
                cpu_evals[r] = acc;
                const ExtField gr = gammas[r];
                for (auto& col : cpu_priv) {
                    for (size_t i = 0; i < pairs; ++i) col[i] = col[2 * i] + gr * (col[2 * i + 1] - col[2 * i]);
                    col.resize(pairs);
                }
                for (auto& col : cpu_pub) {
                    for (size_t i = 0; i < pairs; ++i) col[i] = col[2 * i] + gr * (col[2 * i + 1] - col[2 * i]);
                    col.resize(pairs);
                }
            }
            std::vector<ExtField> cpu_end_priv(priv_in.size()), cpu_end_pub(pub_in.size());
            for (size_t c = 0; c < priv_in.size(); ++c) cpu_end_priv[c] = cpu_priv[c][0];
            for (size_t c = 0; c < pub_in.size(); ++c) cpu_end_pub[c] = cpu_pub[c][0];

            const std::array<uint32_t, 6> test_sr = {0U, 1U, 2U, 4U, 5U, 6U};
            for (uint32_t sr : test_sr) {
                cuda::CudaZeroCheckSession sess(kEll, degree, is_eq_mode, priv_in, pub_in, prog, tau, sr);
                ARCHZKP_CHECK(sess.stream_rounds() == sr);
                for (uint32_t r = 0U; r < kEll; ++r) {
                    std::array<ExtField, 4> ev_gpu{};
                    sess.eval_round_gpu_eq(r, ev_gpu);
                    for (uint32_t k = 0U; k <= degree; ++k) {
                        ARCHZKP_CHECK(ev_gpu[k] == cpu_evals[r][k]);
                    }
                    sess.fold_round(r, gammas[r]);
                }
                std::vector<ExtField> gpu_end_priv(priv_in.size()), gpu_end_pub(pub_in.size());
                sess.fetch_endpoints(gpu_end_priv, gpu_end_pub);
                ARCHZKP_CHECK(gpu_end_priv == cpu_end_priv);
                ARCHZKP_CHECK(gpu_end_pub == cpu_end_pub);

                // Also verify download_state CPU-tail handoff at r_ho = max(kEll - 3, sr)
                cuda::CudaZeroCheckSession sess_ho(kEll, degree, is_eq_mode, priv_in, pub_in, prog, tau, sr);
                const uint32_t r_ho = std::max(kEll - 3U, sr);
                for (uint32_t r = 0U; r < r_ho; ++r) {
                    std::array<ExtField, 4> ev_gpu{};
                    sess_ho.eval_round_gpu_eq(r, ev_gpu);
                    for (uint32_t k = 0U; k <= degree; ++k) {
                        ARCHZKP_CHECK(ev_gpu[k] == cpu_evals[r][k]);
                    }
                    sess_ho.fold_round(r, gammas[r]);
                }
                std::vector<std::vector<ExtField>> ho_priv, ho_pub;
                sess_ho.download_state(ho_priv, ho_pub);
                ARCHZKP_CHECK(ho_priv.size() == priv_in.size() && ho_pub.size() == pub_in.size());
                auto check_tail_cols = [&](std::vector<std::vector<ExtField>>& ho_cols,
                                           std::span<const cuda::GpuZeroCheckColInput> specs,
                                           std::span<const ExtField> expected_end) {
                    for (size_t c = 0; c < specs.size(); ++c) {
                        const uint64_t hi_mask = specs[c].bit_dep_mask >> r_ho;
                        const size_t expected_sz = size_t(1) << popcnt64(hi_mask);
                        ARCHZKP_CHECK(ho_cols[c].size() == expected_sz);
                        for (uint32_t r = r_ho; r < kEll; ++r) {
                            if (((specs[c].bit_dep_mask >> r) & 1ULL) == 0ULL) continue;
                            const size_t half = ho_cols[c].size() >> 1;
                            const ExtField gr = gammas[r];
                            for (size_t i = 0; i < half; ++i) {
                                ho_cols[c][i] = ho_cols[c][2 * i] + gr * (ho_cols[c][2 * i + 1] - ho_cols[c][2 * i]);
                            }
                            ho_cols[c].resize(half);
                        }
                        ARCHZKP_CHECK(ho_cols[c].size() == 1ULL && ho_cols[c][0] == expected_end[c]);
                    }
                };
                check_tail_cols(ho_priv, priv_in, cpu_end_priv);
                check_tail_cols(ho_pub, pub_in, cpu_end_pub);
            }
        };

        // Case 3a: Horner-Fp fast path on round 0 + multi-round streaming with mixed full & broadcast Fp cols
        {
            const ExtField eta = rng.squeeze_ext("zc3a/eta");
            constexpr uint64_t m0 = 0xFFFULL;  // 12 bits (full)
            constexpr uint64_t m1 = 0x355ULL;  // 6 bits (skips odd low bits & top bits)
            constexpr uint64_t m2 = 0xF00ULL;  // 4 bits (independent of all low 8 bits -> zero folds in S <= 6!)
            constexpr uint64_t mb = 0xAAAULL;  // 6 bits (only odd bits)
            std::vector<Fp> p0(size_t(1) << 12), p1(size_t(1) << 6), p2(size_t(1) << 4), b0(size_t(1) << 6);
            for (size_t i = 0; i < p0.size(); ++i) p0[i] = Fp::from_raw_unchecked((i * 1103515245ULL + 12345ULL) % GOLDILOCKS_P);
            for (size_t i = 0; i < p1.size(); ++i) p1[i] = Fp::from_raw_unchecked((i * 7919ULL + 71ULL) % GOLDILOCKS_P);
            for (size_t i = 0; i < p2.size(); ++i) p2[i] = Fp::from_raw_unchecked((i * 3571ULL + 13ULL) % GOLDILOCKS_P);
            for (size_t i = 0; i < b0.size(); ++i) b0[i] = Fp::from_raw_unchecked((i * 104729ULL + 29ULL) % GOLDILOCKS_P);

            GpuPolyBuilder pb;
            // Horner batch: (p0 * p2 * b0 + p1) * eta + (p0 * p1 - p2 * b0)
            pb.load_priv(0U).load_priv(2U).mul().load_pub(0U).mul().load_priv(1U).add();
            pb.load_priv(0U).load_priv(1U).mul().load_priv(2U).load_pub(0U).mul().sub().horner_step(eta);
            const auto prog = std::move(pb).build();
            auto eval_fn = [eta](const ExtField* p, const ExtField* b) -> ExtField {
                const ExtField r0 = p[0] * p[1] - p[2] * b[0];
                const ExtField r1 = p[0] * p[2] * b[0] + p[1];
                return r0 + eta * r1;
            };
            const std::array<cuda::GpuZeroCheckColInput, 3> priv_in = {{
                {m0, true, p0, {}, false, {}},
                {m1, true, p1, {}, false, {}},
                {m2, true, p2, {}, false, {}},
            }};
            const std::array<cuda::GpuZeroCheckColInput, 1> pub_in = {{
                {mb, true, b0, {}, false, {}},
            }};
            run_zc_parity_case("zc3a_eq", true, 3U, priv_in, pub_in, prog, eval_fn);
            run_zc_parity_case("zc3a_sum", false, 3U, priv_in, pub_in, prog, eval_fn);
        }

        // Case 3b: Mixed cached Fp + streamed Ext + gpu_eq public column (general Ext RPN path)
        {
            constexpr uint64_t m0 = 0xFFFULL;
            constexpr uint64_t m1 = 0x7CFULL;  // 9 bits (skips bits 4, 5, 11)
            constexpr uint64_t mb = 0x0FFULL;  // 8 bits (gpu_eq_point over low 8 bits!)
            std::vector<Fp> p0(size_t(1) << 12);
            std::vector<ExtField> p1(size_t(1) << 9);
            for (size_t i = 0; i < p0.size(); ++i) p0[i] = Fp::from_raw_unchecked((i * 48271ULL + 5ULL) % GOLDILOCKS_P);
            for (size_t i = 0; i < p1.size(); ++i) {
                p1[i] = ExtField(Fp::from_raw_unchecked((i * 17ULL + 1ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 31ULL + 7ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 53ULL + 19ULL) % GOLDILOCKS_P));
            }
            const auto eq_pt = rng.squeeze_ext_vec("zc3b/eq_pt", 8U);

            GpuPolyBuilder pb;
            // b0 * (p0 * p0 * p1 + p1 - p0)  -- degree 3 in (p0, p1) -> degree 4 with b0? Use degree 3: b0 * (p0 * p1 + p1 - p0)
            pb.load_pub(0U).load_priv(0U).load_priv(1U).mul().load_priv(1U).add().load_priv(0U).sub().mul();
            const auto prog = std::move(pb).build();
            auto eval_fn = [](const ExtField* p, const ExtField* b) -> ExtField {
                return b[0] * (p[0] * p[1] + p[1] - p[0]);
            };

            cuda::ScopedGpuTreeDataCache cache;
            ARCHZKP_CHECK(cache.try_cache_fp(p0, 0ULL));
            cuda::GpuZeroCheckColInput pub_eq{};
            pub_eq.is_fp = false;
            pub_eq.bit_dep_mask = mb;
            pub_eq.is_gpu_eq_point = true;
            pub_eq.eq_target_point = eq_pt;
            const std::array<cuda::GpuZeroCheckColInput, 2> priv_in = {{
                {m0, true, p0, {}, false, {}},
                {m1, false, {}, p1, false, {}},
            }};
            const std::array<cuda::GpuZeroCheckColInput, 1> pub_in = {{pub_eq}};
            run_zc_parity_case("zc3b_eq", true, 3U, priv_in, pub_in, prog, eval_fn);
            run_zc_parity_case("zc3b_sum", false, 3U, priv_in, pub_in, prog, eval_fn);
        }

        // Verify 8B ell = 33 ZeroCheck VRAM budget selection (3 full-domain 2^33 Fp cols)
        {
            const uint64_t full33 = (1ULL << 33) - 1ULL;
            cuda::GpuZeroCheckColInput c33{};
            c33.is_fp = true;
            c33.bit_dep_mask = full33;
            const std::array<cuda::GpuZeroCheckColInput, 3> priv33 = {{c33, c33, c33}};
            const uint64_t v_sr4 = cuda::CudaZeroCheckSession::estimate_vram_bytes_for_stream_rounds(33U, priv33, {}, 4U);
            const uint64_t v_sr5 = cuda::CudaZeroCheckSession::estimate_vram_bytes_for_stream_rounds(33U, priv33, {}, 5U);
            const uint64_t v_sr6 = cuda::CudaZeroCheckSession::estimate_vram_bytes_for_stream_rounds(33U, priv33, {}, 6U);
            ARCHZKP_CHECK(v_sr4 <= (56ULL << 30));
            ARCHZKP_CHECK(v_sr5 <= (29ULL << 30));
            ARCHZKP_CHECK(v_sr6 <= (15ULL << 30));
            ARCHZKP_CHECK(cuda::CudaZeroCheckSession::select_stream_rounds(33U, priv33, {}, 29ULL << 30) == 5U);
            ARCHZKP_CHECK(cuda::CudaZeroCheckSession::select_stream_rounds(33U, priv33, {}, 15ULL << 30) == 6U);
        }
    }

    cuda::cuda_iop_release_scratch();
    std::cout << "  [OK] CUDA rebuilt-GKR (rebuilt=0..5 x unit_fp/msb_pair/general), "
                 "streaming JaggedReduction (resident/streamed/cached/compact), & "
                 "streaming ZeroCheck (sr=0..6 x Fp/Horner/Ext/broadcast/gpu_eq) CPU==CUDA bit-exact\n"
              << std::flush;
#endif
}

void test_compact_jagged_imma_codecs_and_arena_parity() {
    using Codec = CompactFpRowSource::Codec;

    // ------------------------------------------------------------------------
    // Part A: End-to-end JaggedReductionProof parity across U8, U16, U32,
    //         I32_MOD_P (extreme signed bounds), FP64, IMPLICIT_ZERO, and
    //         cross-segment multi-codec boundary slices (dense vs compact,
    //         CPU == CUDA bit-for-bit when CUDA is active).
    // ------------------------------------------------------------------------
    {
        const auto reg = RegimeParams::make_fast_test();
        constexpr size_t kData = 512U;
        constexpr size_t kSlice4K = 4096U;
        constexpr size_t kZeroSlice = 1024U;
        constexpr size_t kFp64Slice = 512U;
        constexpr size_t kRows2D = 32U;
        constexpr size_t kCols2D = 53U;
        constexpr size_t kMixedSlice = 1793U;  // Odd length crossing multiple compact segments!

        const std::array specs = {
            JaggedTableSpec::make(0U, "u8_4k", kSlice4K, 12U),
            JaggedTableSpec::make(1U, "u16_4k", kSlice4K, 12U),
            JaggedTableSpec::make(2U, "u32_4k", kSlice4K, 12U),
            JaggedTableSpec::make(3U, "i32_4k", kSlice4K, 12U),
            JaggedTableSpec::make(4U, "zero_1k", kZeroSlice, 10U),
            JaggedTableSpec::make(5U, "fp64_512", kFp64Slice, 9U),
            JaggedTableSpec::make(6U, "i32_2d", kRows2D * kCols2D, 11U),
            JaggedTableSpec::make(7U, "mixed_cross", kMixedSlice, 11U),
        };
        const auto plan = JaggedPackPlan::build(specs, kData);
        const auto regs = build_jagged_row_block_registrations(plan.m_rows_packed, kData);
        const auto layout = JointMatrixLayout::build(0U, false, regs, kData, 256U, reg, true, 4096U);
        const size_t total_cells = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
        std::vector<Fp> dense(total_cells, Fp::zero());

        std::vector<uint8_t> u8_data(kSlice4K);
        std::vector<uint16_t> u16_data(kSlice4K);
        std::vector<uint32_t> u32_data(kSlice4K);
        std::vector<int32_t> i32_data(kSlice4K);
        std::vector<Fp> fp64_data(kFp64Slice);
        std::vector<int32_t> i32_2d_data(kRows2D * kCols2D);

        constexpr std::array<uint8_t, 8> kU8Edges = {0U, 1U, 2U, 127U, 128U, 129U, 254U, 255U};
        constexpr std::array<uint16_t, 8> kU16Edges = {0U, 1U, 255U, 256U, 32767U, 32768U, 65534U, 65535U};
        constexpr std::array<uint32_t, 8> kU32Edges = {
            0U, 1U, 65535U, 65536U, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFFFEU, UINT32_MAX};
        constexpr std::array<int32_t, 16> kI32Edges = {
            -8388608,   // INT24_MIN
            8388607,    // INT24_MAX
            INT32_MIN,
            INT32_MIN + 1,
            -1,
            0,
            1,
            INT32_MAX,
            -256,
            -255,
            -65536,
            65535,
            -16777216,
            16777215,
            -128,
            127,
        };

        for (size_t i = 0ULL; i < kSlice4K; ++i) {
            u8_data[i] = (i < 64ULL) ? kU8Edges[i % kU8Edges.size()] : static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
            u16_data[i] = (i < 64ULL) ? kU16Edges[i % kU16Edges.size()]
                                      : static_cast<uint16_t>((i * 40507U + 131U) & 0xFFFFU);
            u32_data[i] = (i < 64ULL) ? kU32Edges[i % kU32Edges.size()]
                                      : static_cast<uint32_t>(i * 2654435761ULL + 0x9E3779B9ULL);
            i32_data[i] = (i < 128ULL) ? kI32Edges[i % kI32Edges.size()]
                                       : static_cast<int32_t>((i & 1ULL) ? -static_cast<int64_t>((i * 19937ULL) % 8388608ULL)
                                                                         : static_cast<int64_t>((i * 31337ULL) % 8388607ULL));
            dense[plan.slices[0].start_offset + i] = Fp::from_raw_unchecked(u8_data[i]);
            dense[plan.slices[1].start_offset + i] = Fp::from_raw_unchecked(u16_data[i]);
            dense[plan.slices[2].start_offset + i] = Fp::from_raw_unchecked(u32_data[i]);
            dense[plan.slices[3].start_offset + i] = Fp::from_signed(i32_data[i]);
        }
        for (size_t i = 0ULL; i < kFp64Slice; ++i) {
            fp64_data[i] = Fp::from_signed((i & 1ULL) ? -static_cast<int64_t>(i * 1000003ULL + 7ULL)
                                                      : static_cast<int64_t>(i * 999983ULL + 13ULL));
            dense[plan.slices[5].start_offset + i] = fp64_data[i];
        }
        for (size_t i = 0ULL; i < i32_2d_data.size(); ++i) {
            i32_2d_data[i] = kI32Edges[i % kI32Edges.size()];
            dense[plan.slices[6].start_offset + i] = Fp::from_signed(i32_2d_data[i]);
        }

        // Mixed slice 7 splits across U8, U16 (odd start), gap, I32_MOD_P (odd start), U32, IMPLICIT_ZERO, FP64!
        const size_t mix_base = static_cast<size_t>(plan.slices[7].start_offset);
        std::vector<uint8_t> mix_u8(317U);
        std::vector<uint16_t> mix_u16(331U);
        std::vector<int32_t> mix_i32(419U);
        std::vector<uint32_t> mix_u32(311U);
        std::vector<Fp> mix_fp64(200U);
        for (size_t i = 0ULL; i < mix_u8.size(); ++i) {
            mix_u8[i] = kU8Edges[i % kU8Edges.size()];
            dense[mix_base + i] = Fp::from_raw_unchecked(mix_u8[i]);
        }
        const size_t off_mu16 = mix_base + 317U;  // Odd offset!
        for (size_t i = 0ULL; i < mix_u16.size(); ++i) {
            mix_u16[i] = kU16Edges[i % kU16Edges.size()];
            dense[off_mu16 + i] = Fp::from_raw_unchecked(mix_u16[i]);
        }
        // Leave an unrepresented 17-element implicit-zero gap at [off_mu16 + 331, off_mu16 + 348)
        const size_t off_mi32 = off_mu16 + 348U;
        for (size_t i = 0ULL; i < mix_i32.size(); ++i) {
            mix_i32[i] = kI32Edges[i % kI32Edges.size()];
            dense[off_mi32 + i] = Fp::from_signed(mix_i32[i]);
        }
        const size_t off_mu32 = off_mi32 + 419U;  // Odd offset!
        for (size_t i = 0ULL; i < mix_u32.size(); ++i) {
            mix_u32[i] = kU32Edges[i % kU32Edges.size()];
            dense[off_mu32 + i] = Fp::from_raw_unchecked(mix_u32[i]);
        }
        const size_t off_mzero = off_mu32 + 311U;  // Explicit 198-element IMPLICIT_ZERO
        const size_t off_mfp64 = off_mzero + 198U;
        ARCHZKP_CHECK(off_mfp64 + mix_fp64.size() == mix_base + kMixedSlice);
        for (size_t i = 0ULL; i < mix_fp64.size(); ++i) {
            mix_fp64[i] = Fp::from_raw_unchecked(GOLDILOCKS_P - 1ULL - i * 17ULL);
            dense[off_mfp64 + i] = mix_fp64[i];
        }

        const auto as_bytes = []<typename T>(const std::vector<T>& v) {
            return std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T));
        };
        std::vector<CompactFpRowSource::Segment> segs = {
            {plan.slices[0].start_offset, u8_data.size(), Codec::U8, as_bytes(u8_data)},
            {plan.slices[1].start_offset, u16_data.size(), Codec::U16, as_bytes(u16_data)},
            {plan.slices[2].start_offset, u32_data.size(), Codec::U32, as_bytes(u32_data)},
            {plan.slices[3].start_offset, i32_data.size(), Codec::I32_MOD_P, as_bytes(i32_data)},
            {plan.slices[4].start_offset, kZeroSlice, Codec::IMPLICIT_ZERO, {}},
            {plan.slices[5].start_offset, fp64_data.size(), Codec::FP64, as_bytes(fp64_data)},
            {plan.slices[6].start_offset, i32_2d_data.size(), Codec::I32_MOD_P, as_bytes(i32_2d_data)},
            {mix_base, mix_u8.size(), Codec::U8, as_bytes(mix_u8)},
            {off_mu16, mix_u16.size(), Codec::U16, as_bytes(mix_u16)},
            {off_mi32, mix_i32.size(), Codec::I32_MOD_P, as_bytes(mix_i32)},
            {off_mu32, mix_u32.size(), Codec::U32, as_bytes(mix_u32)},
            {off_mzero, 198U, Codec::IMPLICIT_ZERO, {}},
            {off_mfp64, mix_fp64.size(), Codec::FP64, as_bytes(mix_fp64)},
        };
        const auto source = std::make_shared<CompactFpRowSource>(
            layout.m_rows, layout.k_data, std::move(segs),
            std::vector<std::shared_ptr<const void>>{}, std::span<const Fp>(dense));

        std::vector<std::span<const Fp>> row_blocks;
        size_t blk_off = 0ULL;
        for (const auto& r : regs) {
            row_blocks.push_back(std::span<const Fp>(dense).subspan(blk_off, r.num_elems));
            blk_off += r.num_elems;
        }
        const auto dense_tree = JointMasterTree::commit_fp(layout, make_seed(241), row_blocks, false);
        const auto compact_tree = JointMasterTree::commit_fp_compact(layout, make_seed(241), source, false);
        ARCHZKP_CHECK(compact_tree.commitment().root == dense_tree.commitment().root);

        auto make_sink = [&](const JointMasterTree* tree) {
            auto sink = JaggedTreeClaimSink::create(0U, plan, tree);
            sink.set_2d_strided(6U, kRows2D, kCols2D, 6U);
            // Overlapping aligned subslice alias inside I32_MOD_P + cross-boundary odd subslice alias inside mixed!
            const uint32_t al_i32 = sink.add_subslice_alias(3U, 128U, 2048U, 11U);
            const uint32_t al_mix = sink.add_subslice_alias(7U, 13U, 1500U, 11U);
            return std::tuple<JaggedTreeClaimSink, uint32_t, uint32_t>{std::move(sink), al_i32, al_mix};
        };

        Transcript pt_rng("COMPACT_JAGGED_IMMA_PTS");
        const auto pt0 = pt_rng.squeeze_ext_vec("p0", 12U);
        const auto pt1 = pt_rng.squeeze_ext_vec("p1", 12U);
        const auto pt2 = pt_rng.squeeze_ext_vec("p2", 12U);
        const auto pt3 = pt_rng.squeeze_ext_vec("p3", 12U);
        const auto pt3_b = pt_rng.squeeze_ext_vec("p3b", 12U);
        const auto pt4 = pt_rng.squeeze_ext_vec("p4", 10U);
        const auto pt5 = pt_rng.squeeze_ext_vec("p5", 9U);
        const auto pt6 = pt_rng.squeeze_ext_vec("p6", 11U);
        const auto pt7 = pt_rng.squeeze_ext_vec("p7", 11U);
        const auto pt_al_i32 = pt_rng.squeeze_ext_vec("pal3", 11U);
        const auto pt_al_mix = pt_rng.squeeze_ext_vec("pal7", 11U);

        auto run_e2e = [&](const JointMasterTree& tree, bool prefer_cuda) {
            Transcript tp("COMPACT_JAGGED_IMMA_E2E");
            ProverPcsSession pp(reg, make_seed(242), prefer_cuda);
            pp.register_tree(&tree, &tp);
            auto [psink, al_i32, al_mix] = make_sink(&tree);

            auto add_claim_for = [&](uint32_t tid, std::span<const ExtField> pt, ExtField coeff) {
                const ExtField val = psink.eval_logical_mle(tid, pt);
                LinearForm cl;
                cl.add_table_eval(0U, tid, std::vector<ExtField>(pt.begin(), pt.end()), coeff);
                cl.add_const(-(coeff * val));
                ARCHZKP_CHECK(psink.try_intercept_claim(cl));
            };
            add_claim_for(0U, pt0, ExtField::one());
            add_claim_for(1U, pt1, ExtField(Fp::from_raw_unchecked(3ULL)));
            add_claim_for(2U, pt2, ExtField(Fp::from_raw_unchecked(5ULL)));
            add_claim_for(3U, pt3, ExtField(Fp::from_raw_unchecked(7ULL)));
            add_claim_for(3U, pt3_b, ExtField(Fp::from_raw_unchecked(11ULL)));  // Second overlapping term on I32_MOD_P!
            add_claim_for(4U, pt4, ExtField(Fp::from_raw_unchecked(13ULL)));
            add_claim_for(5U, pt5, ExtField(Fp::from_raw_unchecked(17ULL)));
            add_claim_for(6U, pt6, ExtField(Fp::from_raw_unchecked(19ULL)));
            add_claim_for(7U, pt7, ExtField(Fp::from_raw_unchecked(23ULL)));
            add_claim_for(al_i32, pt_al_i32, ExtField(Fp::from_raw_unchecked(29ULL)));
            add_claim_for(al_mix, pt_al_mix, ExtField(Fp::from_raw_unchecked(31ULL)));

            const auto jpf = prove_jagged_reduction("imma/jagged", psink, pp, tp);
            const auto pcs_pf = pp.finalize_and_prove(tp);

            Transcript tv("COMPACT_JAGGED_IMMA_E2E");
            VerifierPcsSession pv(reg);
            pv.register_tree(dense_tree.commitment(), &tv);
            auto [vsink, val_i32, val_mix] = make_sink(nullptr);
            auto add_vclaim = [&](uint32_t tid, std::span<const ExtField> pt, ExtField coeff) {
                const ExtField val = psink.eval_logical_mle(tid, pt);
                LinearForm cl;
                cl.add_table_eval(0U, tid, std::vector<ExtField>(pt.begin(), pt.end()), coeff);
                cl.add_const(-(coeff * val));
                ARCHZKP_CHECK(vsink.try_intercept_claim(cl));
            };
            add_vclaim(0U, pt0, ExtField::one());
            add_vclaim(1U, pt1, ExtField(Fp::from_raw_unchecked(3ULL)));
            add_vclaim(2U, pt2, ExtField(Fp::from_raw_unchecked(5ULL)));
            add_vclaim(3U, pt3, ExtField(Fp::from_raw_unchecked(7ULL)));
            add_vclaim(3U, pt3_b, ExtField(Fp::from_raw_unchecked(11ULL)));
            add_vclaim(4U, pt4, ExtField(Fp::from_raw_unchecked(13ULL)));
            add_vclaim(5U, pt5, ExtField(Fp::from_raw_unchecked(17ULL)));
            add_vclaim(6U, pt6, ExtField(Fp::from_raw_unchecked(19ULL)));
            add_vclaim(7U, pt7, ExtField(Fp::from_raw_unchecked(23ULL)));
            add_vclaim(val_i32, pt_al_i32, ExtField(Fp::from_raw_unchecked(29ULL)));
            add_vclaim(val_mix, pt_al_mix, ExtField(Fp::from_raw_unchecked(31ULL)));

            verify_jagged_reduction("imma/jagged", vsink, jpf, pv, tv);
            pv.finalize_and_verify(pcs_pf, tv);
            ARCHZKP_CHECK(tp.state() == tv.state());

            BinaryWriter bw;
            jpf.serialize(bw);
            pcs_pf.serialize(bw);
            return bw.data();
        };

        const auto cpu_dense_wire = run_e2e(dense_tree, false);
        ARCHZKP_CHECK(run_e2e(compact_tree, false) == cpu_dense_wire);

#if defined(ARCHZKP_CUDA_ENABLED)
        if (is_cuda_available()) {
            // Verify host-backed compact, device-promoted compact, and persistent IOP GPU arena toggle!
            ARCHZKP_CHECK(run_e2e(dense_tree, true) == cpu_dense_wire);
            ARCHZKP_CHECK(run_e2e(compact_tree, true) == cpu_dense_wire);

            const bool prev_arena = cuda::cuda_is_iop_arena_enabled();
            cuda::cuda_set_iop_arena_enabled(true);
            ARCHZKP_CHECK(cuda::cuda_is_iop_arena_enabled());
            ARCHZKP_CHECK(compact_tree.try_promote_compact_to_device(0U));
            // Run two consecutive proofs with persistent IOP GPU arena enabled + cuda_iop_release_scratch() between.
            ARCHZKP_CHECK(run_e2e(compact_tree, true) == cpu_dense_wire);
            cuda::cuda_iop_release_scratch();
            ARCHZKP_CHECK(run_e2e(compact_tree, true) == cpu_dense_wire);
            cuda::cuda_release_iop_arena();
            cuda::cuda_set_iop_arena_enabled(prev_arena);
        }
#endif
    }

    // ------------------------------------------------------------------------
    // Part B (CUDA): Direct CudaJaggedReductionSession round-by-round IMMA
    //                verification across r=0, r=1..4, and IMMA multi-round
    //                folding (rs=5, 6) with multi-chunk double-buffered host
    //                streaming, device-backed, and mixed host+device segments.
    // ------------------------------------------------------------------------
#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        constexpr uint32_t kEll = 15U;
        constexpr size_t kNPack = 22531ULL;  // Multi-chunk (> 20 x 1024) + odd tail!
        Transcript rng("TEST_IMMA_JAGGED_DIRECT");

        std::vector<Fp> d_dense(kNPack, Fp::zero());
        std::vector<CompactFpRowSource::Segment> segments;
        auto push_seg = [&]<typename T>(size_t beg, Codec codec, const std::vector<T>& vals) {
            const auto bytes = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(vals.data()), vals.size() * sizeof(T));
            segments.push_back({beg, vals.size(), codec, bytes});
            for (size_t i = 0ULL; i < vals.size(); ++i) {
                if constexpr (std::is_same_v<T, Fp>) {
                    d_dense[beg + i] = vals[i];
                } else {
                    d_dense[beg + i] = Fp::from_signed(vals[i]);
                }
            }
        };

        std::vector<uint8_t> s_u8(4096U);
        std::vector<uint16_t> s_u16(4096U);
        std::vector<uint32_t> s_u32(4096U);
        std::vector<int32_t> s_i32(4608U);
        std::vector<int32_t> s_i32_odd(2047U);  // Odd start & odd length!
        std::vector<Fp> s_fp64(kNPack - 19584U);

        for (size_t i = 0ULL; i < s_u8.size(); ++i) s_u8[i] = static_cast<uint8_t>((i * 251U + 13U) & 0xFFU);
        for (size_t i = 0ULL; i < s_u16.size(); ++i) s_u16[i] = static_cast<uint16_t>((i * 65521U + 7U) & 0xFFFFU);
        for (size_t i = 0ULL; i < s_u32.size(); ++i) s_u32[i] = static_cast<uint32_t>(i * 2654435761ULL + 0xDEADBEEFULL);
        constexpr std::array<int32_t, 8> kSignedCorners = {
            -8388608, 8388607, INT32_MIN, INT32_MIN + 1, -1, 0, 1, INT32_MAX};
        for (size_t i = 0ULL; i < s_i32.size(); ++i) {
            s_i32[i] = (i < 256ULL) ? kSignedCorners[i % kSignedCorners.size()]
                                    : static_cast<int32_t>(static_cast<int64_t>((i * 1103515245ULL) & 0xFFFFFFFFULL) - (1LL << 31));
        }
        for (size_t i = 0ULL; i < s_i32_odd.size(); ++i) {
            s_i32_odd[i] = kSignedCorners[(i * 3ULL + 1ULL) % kSignedCorners.size()];
        }
        for (size_t i = 0ULL; i < s_fp64.size(); ++i) {
            s_fp64[i] = Fp::from_raw_unchecked(GOLDILOCKS_P - 1ULL - ((i * 97ULL) % 100000ULL));
        }

        push_seg(0U, Codec::U8, s_u8);                          // [0, 4096)
        push_seg(4096U, Codec::U16, s_u16);                     // [4096, 8192)
        push_seg(8192U, Codec::U32, s_u32);                     // [8192, 12288)
        push_seg(12288U, Codec::I32_MOD_P, s_i32);              // [12288, 16896)
        segments.push_back({16896U, 513U, Codec::IMPLICIT_ZERO, {}});  // [16896, 17409)
        push_seg(17409U, Codec::I32_MOD_P, s_i32_odd);          // [17409, 19456) (odd start!)
        // Gap [19456, 19584)
        push_seg(19584U, Codec::FP64, s_fp64);                  // [19584, 22531)

        cuda::GpuJaggedWeightPlan plan;
        auto push_eq = [&](const std::vector<ExtField>& v) -> uint64_t {
            const uint64_t off = static_cast<uint64_t>(plan.eq_slab.size());
            plan.eq_slab.insert(plan.eq_slab.end(), v.begin(), v.end());
            return off;
        };
        auto add_1d = [&](std::string tag, uint64_t start, uint64_t len, uint32_t ell_t, uint32_t m_lo) {
            const auto pt = rng.squeeze_ext_vec(tag, ell_t);
            const ExtField sc = rng.squeeze_ext(tag + "_sc");
            const auto eq_lo = build_eq_table(std::span<const ExtField>(pt).first(m_lo));
            auto eq_hi = build_eq_table(std::span<const ExtField>(pt).subspan(m_lo));
            for (auto& e : eq_hi) e *= sc;
            cuda::GpuJaggedTerm1D t{};
            t.start_offset = start;
            t.len = len;
            t.eq_lo_off = push_eq(eq_lo);
            t.eq_hi_off = push_eq(eq_hi);
            t.lo_mask = (1ULL << m_lo) - 1ULL;
            t.m_lo = m_lo;
            plan.terms_1d.push_back(t);
        };
        // Aligned 1D terms hitting U8, U16, U32, I32_MOD_P with m_lo = 6 (L=64) and m_lo = 7 (L=128):
        add_1d("t_all_low", 0ULL, 16384ULL, 14U, 7U);          // Spans U8+U16+U32+I32_MOD_P!
        add_1d("t_overlap_i32", 12288ULL, 7168ULL, 13U, 6U);   // Overlaps I32_MOD_P + IMPLICIT_ZERO + odd-start I32!
        add_1d("t_odd_start", 129ULL, 4096ULL, 12U, 6U);       // Odd start overlapping aligned U8+U16!
        add_1d("t_tail_fp64", 19456ULL, kNPack - 19456ULL, 12U, 6U);
        // Overlapping 2D strided term across U16/U32 boundary:
        {
            const auto ptr = rng.squeeze_ext_vec("t2r", 4U);
            const auto ptc = rng.squeeze_ext_vec("t2c", 8U);
            const ExtField sc = rng.squeeze_ext("t2sc");
            auto eq_rows = build_eq_table(ptr);
            for (auto& e : eq_rows) e *= sc;
            cuda::GpuJaggedTerm2D t{};
            t.start_offset = 7500ULL;
            t.num_rows_2d = 13ULL;
            t.row_len_2d = 173ULL;
            t.eq_rows_off = push_eq(eq_rows);
            t.eq_clo_off = push_eq(build_eq_table(std::span<const ExtField>(ptc).first(4U)));
            t.eq_chi_off = push_eq(build_eq_table(std::span<const ExtField>(ptc).subspan(4U)));
            t.clo_mask = 15ULL;
            t.m_lo = 4U;
            plan.terms_2d.push_back(t);
        }

        // Exact CPU reference W and SumCheck evals/endpoints
        std::vector<ExtField> w_ref(kNPack, ExtField::zero());
        for (const auto& t : plan.terms_1d) {
            for (uint64_t u = 0ULL; u < t.len; ++u) {
                w_ref[static_cast<size_t>(t.start_offset + u)] +=
                    plan.eq_slab[static_cast<size_t>(t.eq_lo_off + (u & t.lo_mask))] *
                    plan.eq_slab[static_cast<size_t>(t.eq_hi_off + (u >> t.m_lo))];
            }
        }
        for (const auto& t : plan.terms_2d) {
            for (uint64_t r = 0ULL; r < t.num_rows_2d; ++r) {
                const ExtField rs = plan.eq_slab[static_cast<size_t>(t.eq_rows_off + r)];
                for (uint64_t c = 0ULL; c < t.row_len_2d; ++c) {
                    const ExtField cw =
                        plan.eq_slab[static_cast<size_t>(t.eq_clo_off + (c & t.clo_mask))] *
                        plan.eq_slab[static_cast<size_t>(t.eq_chi_off + (c >> t.m_lo))];
                    w_ref[static_cast<size_t>(t.start_offset + r * t.row_len_2d + c)] += rs * cw;
                }
            }
        }
        const auto gammas = rng.squeeze_ext_vec("imma_gammas", kEll);
        std::vector<ExtField> d_cur(kNPack), w_cur = w_ref;
        for (size_t i = 0ULL; i < kNPack; ++i) d_cur[i] = ExtField(d_dense[i]);
        std::vector<std::array<ExtField, 3>> cpu_evals(kEll);
        for (uint32_t r = 0U; r < kEll; ++r) {
            const size_t len = d_cur.size();
            const size_t pairs = (len + 1ULL) >> 1;
            ExtField f0 = ExtField::zero(), f1 = ExtField::zero(), f2 = ExtField::zero();
            for (size_t i = 0ULL; i < pairs; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const ExtField d0 = d_cur[i0];
                const ExtField d1 = (i1 < len) ? d_cur[i1] : ExtField::zero();
                const ExtField w0 = w_cur[i0];
                const ExtField w1 = (i1 < len) ? w_cur[i1] : ExtField::zero();
                f0 += d0 * w0;
                f1 += d1 * w1;
                f2 += ((d1 + d1) - d0) * ((w1 + w1) - w0);
            }
            cpu_evals[r] = {f0, f1, f2};
            std::vector<ExtField> nd(pairs), nw(pairs);
            const ExtField gr = gammas[r];
            for (size_t i = 0ULL; i < pairs; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const ExtField d0 = d_cur[i0];
                const ExtField d1 = (i1 < len) ? d_cur[i1] : ExtField::zero();
                const ExtField w0 = w_cur[i0];
                const ExtField w1 = (i1 < len) ? w_cur[i1] : ExtField::zero();
                nd[i] = d0 + gr * (d1 - d0);
                nw[i] = w0 + gr * (w1 - w0);
            }
            d_cur = std::move(nd);
            w_cur = std::move(nw);
        }
        const std::pair<ExtField, ExtField> cpu_end = {d_cur[0], w_cur[0]};

        auto verify_session = [&](const CompactFpRowSource& src, uint32_t forced_rs) {
            auto sess = cuda::CudaJaggedReductionSession::try_create(src, kNPack, kEll, plan, forced_rs);
            ARCHZKP_CHECK(sess != nullptr);
            ARCHZKP_CHECK(sess->stream_rounds() == forced_rs);
            for (uint32_t r = 0U; r < kEll; ++r) {
                std::array<ExtField, 3> ev{};
                sess->eval_round(r, ev);
                ARCHZKP_CHECK(ev == cpu_evals[r]);
                sess->fold_round(r, gammas[r]);
            }
            ARCHZKP_CHECK(sess->fetch_endpoints() == cpu_end);
        };

        const size_t domain = size_t(1) << kEll;
        // 1. Host-backed double-buffered compact streaming across rs = 1, 2, 5, 6!
        CompactFpRowSource host_src(1U, domain, segments);
        for (uint32_t rs : {1U, 2U, 5U, 6U}) {
            verify_session(host_src, rs);
        }
        // 2. Device-promoted compact across rs = 1, 2, 5, 6!
        ARCHZKP_CHECK(host_src.try_promote_compact_to_device(0U));
        for (uint32_t rs : {1U, 2U, 5U, 6U}) {
            verify_session(host_src, rs);
        }
        // 3. Mixed host + device compact segments!
        std::vector<CompactFpRowSource::Segment> mixed_segs;
        {
            const auto read = host_src.lock_device_segments_in_range(0U, kNPack);
            size_t idx = 0ULL;
            for (const auto& s : read.segments()) {
                CompactFpRowSource::Segment copy = s;
                if ((idx & 1ULL) == 0ULL) {
                    copy.device_bytes = nullptr;
                    copy.device_owner.reset();
                } else {
                    copy.bytes = {};
                }
                mixed_segs.push_back(std::move(copy));
                ++idx;
            }
        }
        const CompactFpRowSource mixed_src(1U, domain, std::move(mixed_segs));
        for (uint32_t rs : {1U, 5U, 6U}) {
            verify_session(mixed_src, rs);
        }
        cuda::cuda_release_iop_arena();
    }
#endif

    std::cout << "  [OK] Compact Jagged IMMA codecs (U8/U16/U32/I32_MOD_P/FP64/IMPLICIT_ZERO), "
                 "mixed cross-boundary slices, double-buffered streaming & IOP arena parity\n"
              << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        const std::string_view mode(argv[1]);
        const char* cap = mode == "--vram-logup-admit" ? "896" :
                          mode == "--vram-logup-fallback" ? "128" :
                          mode == "--vram-jagged" ? "4096" : nullptr;
        if (argc != 2 || cap == nullptr) {
            std::cerr << "Expected --vram-logup-admit, --vram-logup-fallback, or --vram-jagged\n";
            return 1;
        }
#if defined(ARCHZKP_CUDA_ENABLED)
        // The CUDA VRAM envelope reads the environment once per process.
#if defined(_WIN32)
        ARCHZKP_CHECK(_putenv_s("ARCHZKP_VRAM_CAP_MIB", cap) == 0);
#else
        ARCHZKP_CHECK(setenv("ARCHZKP_VRAM_CAP_MIB", cap, 1) == 0);
#endif
        if (is_cuda_available()) {
            if (mode == "--vram-jagged") {
                test_cuda_jagged_vram_cap();
            } else {
                test_cuda_logup_vram_cap(mode == "--vram-logup-admit");
            }
            std::cout << "[PASS] " << mode << '\n';
            return 0;
        }
#endif
        std::cout << "[SKIP] " << mode << " requires CUDA\n";
        return 0;
    }
    std::cout << "[RUN] test_m3_iop_logupgkr_gadgets (CUDA available=" << (is_cuda_available() ? "yes" : "no") << ")\n";

    test_gruen_zerocheck_all_modes_and_lazy_broadcast();
    test_logup_gkr_batched_multi_column_and_poles();
    test_authfold_2axis_and_sumbridge();
    test_sat_round_shift12_boundaries_attacks_and_cuda_parity();
    test_audit_regressions_m3();
    test_round1_iop_audit_regressions();
    test_logup_star_and_jagged_reduction_v2();
    test_compact_iop_proof_parity();
    test_compact_jagged_imma_codecs_and_arena_parity();
    test_cuda_logup_source_admission();
    test_cuda_rebuilt_gkr_and_streaming_jagged_parity();

    std::cout << "[PASS] test_m3_iop_logupgkr_gadgets\n";
    return 0;
}
