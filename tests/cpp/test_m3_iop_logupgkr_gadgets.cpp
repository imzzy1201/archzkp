#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/iop/iop.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

#if defined(ARCHZKP_CUDA_ENABLED)
void test_cuda_rebuilt_gkr_and_streamed_zerocheck_parity() {
    if (!is_cuda_available()) {
        std::cout << "  [SKIP] CUDA unavailable; skipping rebuilt GKR / streamed ZeroCheck parity tests\n" << std::flush;
        return;
    }

    // 1. Estimator & auto-selection monotonicity checks for ell = 30, 31, 32
    {
        for (uint32_t ell : {30U, 31U, 32U}) {
            uint64_t prev = cuda::CudaLogUpGkrTree::estimate_vram_bytes(ell, true, 0U);
            for (uint32_t rb = 1U; rb <= cuda::CudaLogUpGkrTree::kMaxRebuilt; ++rb) {
                const uint64_t cur = cuda::CudaLogUpGkrTree::estimate_vram_bytes(ell, true, rb);
                ARCHZKP_CHECK(cur < prev);
                prev = cur;
            }
        }
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::estimate_vram_bytes(31U, true, 2U) <= (26ULL << 30));
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::estimate_vram_bytes(32U, true, 3U) <= (26ULL << 30));
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(30U, true, 60ULL << 30) == 0U);
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(30U, true, 47ULL << 30) == 1U);
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(31U, true, 30ULL << 30) == 2U);
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(32U, true, 30ULL << 30) == 3U);
        ARCHZKP_CHECK(cuda::CudaLogUpGkrTree::select_rebuilt(30U, true, 1ULL << 20) == UINT32_MAX);
    }

    // Helper: deterministic ExtField & split-eq generator on CPU
    auto make_ext = [](uint64_t s) -> ExtField {
        const uint64_t a = (s * 0x9E3779B97F4A7C15ULL + 17ULL) % GOLDILOCKS_P;
        const uint64_t b = ((s ^ 0xBF58476D1CE4E5B9ULL) * 0x94D049BB133111EBULL + 31ULL) % GOLDILOCKS_P;
        const uint64_t c = ((s + 1337ULL) * 0xD6E8FEB86659FD93ULL + 53ULL) % GOLDILOCKS_P;
        return ExtField(Fp::from_raw_unchecked(a), Fp::from_raw_unchecked(b), Fp::from_raw_unchecked(c));
    };
    auto build_eq_cpu = [](std::span<const ExtField> pt) -> std::vector<ExtField> {
        std::vector<ExtField> eq(size_t(1) << pt.size(), ExtField::one());
        size_t len = 1;
        const ExtField one = ExtField::one();
        for (const ExtField& t : pt) {
            const ExtField om = one - t;
            for (size_t i = len; i > 0; --i) {
                const ExtField v = eq[i - 1];
                eq[i - 1] = v * om;
                eq[len + (i - 1)] = v * t;
            }
            len <<= 1;
        }
        return eq;
    };

    // 2. CudaLogUpGkrTree bit-exact CPU == CUDA parity for rebuilt = 0, 1, 2, 3, 4
    //    across unit_fp, unit_p multi-col, and general negated private-p (cached & uncached)!
    {
        constexpr uint32_t kEll = 14U;
        constexpr size_t kN = size_t(1) << kEll;
        std::vector<Fp> col0_fp(kN);
        std::vector<ExtField> col1_ext(kN);
        std::vector<Fp> mult_fp(kN);
        for (size_t i = 0; i < kN; ++i) {
            col0_fp[i] = Fp::from_raw_unchecked((i * 1315423911ULL + 7ULL) % 65536ULL);
            col1_ext[i] = make_ext(i + 10000ULL);
            mult_fp[i] = Fp::from_raw_unchecked((i * 2654435761ULL + 3ULL) % 257ULL);
        }
        const ExtField gamma = make_ext(999991ULL);
        const std::array<ExtField, 1> alphas = {make_ext(777773ULL)};

        auto check_gkr_case = [&](int mode, bool use_cache, std::span<const uint32_t> rebuilts) {
            // mode 0 = unit_fp (1 Fp col, mu=1), mode 1 = unit_p multi-col (Fp + Ext, mu=1),
            // mode 2 = general table (Fp + Ext, private mult, negate_p=true)
            cuda::ScopedGpuTreeDataCache cache;
            if (use_cache) {
                ARCHZKP_CHECK(cache.try_cache_fp(col0_fp, 0ULL));
                if (mode >= 1) ARCHZKP_CHECK(cache.try_cache_ext(col1_ext, 0ULL));
                if (mode == 2) ARCHZKP_CHECK(cache.try_cache_fp(mult_fp, 0ULL));
            }

            // Build exact CPU reference layers (half-strided pairing)
            std::vector<std::vector<ExtField>> cpu_p(kEll + 1U), cpu_q(kEll + 1U);
            cpu_p[kEll].resize(kN);
            cpu_q[kEll].resize(kN);
            for (size_t i = 0; i < kN; ++i) {
                ExtField val(col0_fp[i]);
                if (mode >= 1) val += alphas[0] * col1_ext[i];
                cpu_q[kEll][i] = gamma - val;
                ARCHZKP_CHECK(!cpu_q[kEll][i].is_zero());
                cpu_p[kEll][i] = (mode == 2) ? (-ExtField(mult_fp[i])) : ExtField::one();
            }
            for (int lv = static_cast<int>(kEll) - 1; lv >= 0; --lv) {
                const size_t half = size_t(1) << static_cast<uint32_t>(lv);
                cpu_p[lv].resize(half);
                cpu_q[lv].resize(half);
                for (size_t x = 0; x < half; ++x) {
                    const ExtField p0 = cpu_p[lv + 1][x];
                    const ExtField q0 = cpu_q[lv + 1][x];
                    const ExtField p1 = cpu_p[lv + 1][x + half];
                    const ExtField q1 = cpu_q[lv + 1][x + half];
                    cpu_p[lv][x] = p0 * q1 + p1 * q0;
                    cpu_q[lv][x] = q0 * q1;
                }
            }

            cuda::GpuLogUpSegmentSource src;
            src.num_rows = kN;
            src.gamma = gamma;
            src.p_is_const_one = (mode != 2);
            src.negate_p = (mode == 2);
            constexpr uint64_t kFullMask = (1ULL << kEll) - 1ULL;
            cuda::GpuLogUpColSource c0;
            c0.is_fp = true;
            c0.bit_dep_mask = kFullMask;
            c0.fp_data = col0_fp;
            src.val_cols.push_back(c0);
            if (mode >= 1) {
                src.alphas = alphas;
                cuda::GpuLogUpColSource c1;
                c1.is_fp = false;
                c1.bit_dep_mask = kFullMask;
                c1.ext_data = col1_ext;
                src.val_cols.push_back(c1);
            }
            if (mode == 2) {
                src.p_col.is_fp = true;
                src.p_col.bit_dep_mask = kFullMask;
                src.p_col.fp_data = mult_fp;
            }

            for (uint32_t rb : rebuilts) {
                cuda::CudaLogUpGkrTree tree(src, "test_rb", rb);
                ARCHZKP_CHECK(tree.ell() == kEll);
                ARCHZKP_CHECK(tree.rebuilt() == rb);
                ARCHZKP_CHECK(tree.slab_max_layer() == kEll - 1U - rb);

                const auto [rp, rq] = tree.root_values();
                ARCHZKP_CHECK(rp == cpu_p[0][0]);
                ARCHZKP_CHECK(rq == cpu_q[0][0]);

                // Verify slab layers via copy_layer_to_host
                for (uint32_t lv = 1U; lv <= std::min<uint32_t>(3U, tree.slab_max_layer()); ++lv) {
                    std::vector<ExtField> hp, hq;
                    tree.copy_layer_to_host(lv, hp, hq);
                    ARCHZKP_CHECK(hp == cpu_p[lv]);
                    ARCHZKP_CHECK(hq == cpu_q[lv]);
                }

                // Verify EVERY GKR layer k = 1 .. ell - 1 (both Phase A and Phase B!)
                for (uint32_t k = 1U; k < kEll; ++k) {
                    const size_t half_k = size_t(1) << k;
                    std::vector<ExtField> tau_k(k);
                    std::vector<ExtField> gammas_k(k);
                    for (uint32_t r = 0U; r < k; ++r) {
                        tau_k[r] = make_ext(50000ULL + k * 97ULL + r);
                        gammas_k[r] = make_ext(80000ULL + k * 131ULL + r);
                    }
                    const ExtField lam_k = make_ext(30000ULL + k * 29ULL);

                    // CPU layer arrays
                    std::vector<ExtField> cp0(cpu_p[k + 1].begin(), cpu_p[k + 1].begin() + static_cast<ptrdiff_t>(half_k));
                    std::vector<ExtField> cq0(cpu_q[k + 1].begin(), cpu_q[k + 1].begin() + static_cast<ptrdiff_t>(half_k));
                    std::vector<ExtField> cp1(cpu_p[k + 1].begin() + static_cast<ptrdiff_t>(half_k), cpu_p[k + 1].end());
                    std::vector<ExtField> cq1(cpu_q[k + 1].begin() + static_cast<ptrdiff_t>(half_k), cpu_q[k + 1].end());

                    tree.begin_layer_with_tau(k, tau_k);
                    const bool test_partial_dl = (k == kEll - 1U && rb >= 1U);
                    const uint32_t r_stop = test_partial_dl
                        ? std::max<uint32_t>(k - 3U, std::min<uint32_t>(k, tree.active_stream_rounds()))
                        : k;

                    for (uint32_t r = 0U; r < r_stop; ++r) {
                        const uint32_t rem = k - 1U - r;
                        const size_t h = size_t(1) << rem;
                        const auto eq_tbl = build_eq_cpu(std::span<const ExtField>(tau_k).subspan(r + 1U, rem));
                        std::array<ExtField, 3> cpu_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
                        for (size_t idx = 0; idx < h; ++idx) {
                            const ExtField w = eq_tbl[idx];
                            const size_t i0 = 2 * idx;
                            const size_t i1 = i0 + 1;
                            const ExtField t0 = cp0[i0] + lam_k * cq0[i0];
                            const ExtField t1 = cp0[i1] + lam_k * cq0[i1];
                            const ExtField t2 = (t1 + t1) - t0;
                            const ExtField q0_2 = (cq0[i1] + cq0[i1]) - cq0[i0];
                            const ExtField q1_2 = (cq1[i1] + cq1[i1]) - cq1[i0];
                            const ExtField p1_2 = (cp1[i1] + cp1[i1]) - cp1[i0];
                            cpu_ev[0] += w * (t0 * cq1[i0] + cp1[i0] * cq0[i0]);
                            cpu_ev[1] += w * (t1 * cq1[i1] + cp1[i1] * cq0[i1]);
                            cpu_ev[2] += w * (t2 * q1_2 + p1_2 * q0_2);
                        }

                        std::array<ExtField, 3> gpu_ev{};
                        if (k == kEll - 1U && r == 0U && rem >= 2U) {
                            // Exercise explicit eval_layer_round with asymmetric (eq_lo = full, eq_hi = 1) split!
                            const std::array<ExtField, 1> eq_hi_one = {ExtField::one()};
                            tree.eval_layer_round(r, eq_tbl, eq_hi_one, lam_k, gpu_ev);
                        } else {
                            tree.eval_layer_round_gpu_eq(r, lam_k, gpu_ev);
                        }
                        ARCHZKP_CHECK(gpu_ev[0] == cpu_ev[0]);
                        ARCHZKP_CHECK(gpu_ev[1] == cpu_ev[1]);
                        ARCHZKP_CHECK(gpu_ev[2] == cpu_ev[2]);

                        const ExtField gr = gammas_k[r];
                        tree.fold_layer_round(r, gr);
                        for (size_t i = 0; i < h; ++i) {
                            cp0[i] = cp0[2 * i] + gr * (cp0[2 * i + 1] - cp0[2 * i]);
                            cq0[i] = cq0[2 * i] + gr * (cq0[2 * i + 1] - cq0[2 * i]);
                            cp1[i] = cp1[2 * i] + gr * (cp1[2 * i + 1] - cp1[2 * i]);
                            cq1[i] = cq1[2 * i] + gr * (cq1[2 * i + 1] - cq1[2 * i]);
                        }
                        cp0.resize(h);
                        cq0.resize(h);
                        cp1.resize(h);
                        cq1.resize(h);
                    }

                    if (r_stop == k) {
                        const auto gpu_end = tree.finish_layer();
                        ARCHZKP_CHECK(gpu_end[0] == cp0[0]);
                        ARCHZKP_CHECK(gpu_end[1] == cq0[0]);
                        ARCHZKP_CHECK(gpu_end[2] == cp1[0]);
                        ARCHZKP_CHECK(gpu_end[3] == cq1[0]);
                    } else {
                        std::vector<ExtField> dp0, dq0, dp1, dq1;
                        tree.download_active_layer(dp0, dq0, dp1, dq1);
                        ARCHZKP_CHECK(dp0 == cp0);
                        ARCHZKP_CHECK(dq0 == cq0);
                        ARCHZKP_CHECK(dp1 == cp1);
                        ARCHZKP_CHECK(dq1 == cq1);
                    }
                }
            }
        };

        const std::array<uint32_t, 5> rb_all = {0U, 1U, 2U, 3U, 4U};
        const std::array<uint32_t, 4> rb_03 = {0U, 1U, 2U, 3U};
        check_gkr_case(0, false, rb_all);
        check_gkr_case(0, true, rb_all);
        check_gkr_case(1, false, rb_03);
        check_gkr_case(1, true, rb_03);
        check_gkr_case(2, false, rb_03);
        check_gkr_case(2, true, rb_03);

        // Pole detection parity across rebuilt = 0, 1, 2, 3 (unit_fp AND general)
        {
            std::vector<Fp> pole_col(4096, Fp::from_raw_unchecked(11ULL));
            pole_col[3117] = Fp::from_raw_unchecked(42ULL);
            cuda::GpuLogUpSegmentSource psrc;
            psrc.num_rows = 4096ULL;
            psrc.gamma = ExtField(Fp::from_raw_unchecked(42ULL));
            psrc.p_is_const_one = true;
            cuda::GpuLogUpColSource pc0;
            pc0.is_fp = true;
            pc0.bit_dep_mask = (1ULL << 12U) - 1ULL;
            pc0.fp_data = pole_col;
            psrc.val_cols.push_back(pc0);
            for (uint32_t rb : rb_03) {
                bool threw_pole = false;
                try {
                    cuda::CudaLogUpGkrTree bad_tree(psrc, "pole_ufp", rb);
                } catch (const LogUpPoleAbortError&) {
                    threw_pole = true;
                }
                ARCHZKP_CHECK(threw_pole);
            }
            psrc.p_is_const_one = false;
            psrc.negate_p = true;
            psrc.p_col = pc0;
            for (uint32_t rb : rb_03) {
                bool threw_pole = false;
                try {
                    cuda::CudaLogUpGkrTree bad_tree(psrc, "pole_gen", rb);
                } catch (const LogUpPoleAbortError&) {
                    threw_pole = true;
                }
                ARCHZKP_CHECK(threw_pole);
            }
        }
    }

    // 3. CudaZeroCheckSession bit-exact stream_rounds = 0..4 parity
    //    (Horner-Fp POINTWISE + broadcast + gpu_eq_point, Pure-Fp SUM, Ext EQ_EVAL, AND 2^21 multi-strip!)
    {
        auto run_zc_parity = [&](uint32_t ell,
                                 uint32_t degree,
                                 bool is_eq_mode,
                                 std::span<const cuda::GpuZeroCheckColInput> priv_in,
                                 std::span<const cuda::GpuZeroCheckColInput> pub_in,
                                 std::span<const GpuPolyInst> prog,
                                 std::span<const ExtField> tau,
                                 std::span<const uint32_t> stream_list,
                                 bool check_mono) {
            if (check_mono) {
                uint64_t prev_vram = cuda::CudaZeroCheckSession::estimate_vram_bytes(ell, priv_in, pub_in, 0U);
                for (uint32_t s = 1U; s <= cuda::CudaZeroCheckSession::kMaxStreamRounds; ++s) {
                    const uint64_t cur_vram = cuda::CudaZeroCheckSession::estimate_vram_bytes(ell, priv_in, pub_in, s);
                    ARCHZKP_CHECK(cur_vram <= prev_vram);
                    prev_vram = cur_vram;
                }
            }
            std::vector<ExtField> gammas(ell);
            for (uint32_t r = 0U; r < ell; ++r) gammas[r] = make_ext(700000ULL + ell * 37ULL + r);

            std::vector<std::array<ExtField, 4>> ref_evals(ell);
            std::vector<ExtField> ref_pe(priv_in.size()), ref_be(pub_in.size());
            {
                cuda::CudaZeroCheckSession ref_sess(ell, degree, is_eq_mode, priv_in, pub_in, prog, tau, 0U);
                ARCHZKP_CHECK(ref_sess.stream_rounds() == 0U);
                for (uint32_t r = 0U; r < ell; ++r) {
                    ref_sess.eval_round_gpu_eq(r, ref_evals[r]);
                    ref_sess.fold_round(r, gammas[r]);
                }
                ref_sess.fetch_endpoints(ref_pe, ref_be);
            }

            for (uint32_t s : stream_list) {
                cuda::CudaZeroCheckSession sess(ell, degree, is_eq_mode, priv_in, pub_in, prog, tau, s);
                ARCHZKP_CHECK(sess.stream_rounds() == s);
                for (uint32_t r = 0U; r < ell; ++r) {
                    std::array<ExtField, 4> ev{};
                    sess.eval_round_gpu_eq(r, ev);
                    for (uint32_t k = 0U; k <= degree; ++k) {
                        ARCHZKP_CHECK(ev[k] == ref_evals[r][k]);
                    }
                    sess.fold_round(r, gammas[r]);
                }
                std::vector<ExtField> pe(priv_in.size()), be(pub_in.size());
                sess.fetch_endpoints(pe, be);
                ARCHZKP_CHECK(pe == ref_pe);
                ARCHZKP_CHECK(be == ref_be);
            }
        };

        // 3a. Horner-batched pure-Fp POINTWISE (ell = 12, deg = 3) with broadcast priv col + gpu_eq pub col + full pub col
        {
            constexpr uint32_t kEll = 12U;
            constexpr size_t kN = size_t(1) << kEll;
            constexpr uint64_t kFullMask = (1ULL << kEll) - 1ULL;
            constexpr uint64_t kBcastMask = 0x3C3ULL;  // 6 non-contiguous bits -> size 64
            std::vector<Fp> p0(kN), p1(kN), p2(64), b1(kN);
            for (size_t i = 0; i < kN; ++i) {
                p0[i] = Fp::from_raw_unchecked((i * 17ULL + 5ULL) % 10007ULL);
                p1[i] = Fp::from_raw_unchecked((i * 31ULL + 11ULL) % 10007ULL);
                b1[i] = Fp::from_raw_unchecked((i * 13ULL + 29ULL) % 10007ULL);
            }
            for (size_t i = 0; i < 64; ++i) p2[i] = Fp::from_raw_unchecked(i * 41ULL + 3ULL);

            std::vector<ExtField> tau(kEll);
            for (uint32_t r = 0U; r < kEll; ++r) tau[r] = make_ext(110000ULL + r);
            std::vector<ExtField> eq_pt(4);
            for (uint32_t j = 0U; j < 4U; ++j) eq_pt[j] = make_ext(120000ULL + j);

            std::array<cuda::GpuZeroCheckColInput, 3> priv_in{};
            priv_in[0] = {kFullMask, true, p0, {}, false, {}};
            priv_in[1] = {kFullMask, true, p1, {}, false, {}};
            priv_in[2] = {kBcastMask, true, p2, {}, false, {}};
            std::array<cuda::GpuZeroCheckColInput, 2> pub_in{};
            pub_in[0] = {0x0FULL, false, {}, {}, true, eq_pt};
            pub_in[1] = {kFullMask, true, b1, {}, false, {}};

            // Relation 0: p0*p1*p2 - b1; Relation 1: (p0 - p1)^2 + b1; Horner batched with eta
            const ExtField eta = make_ext(130000ULL);
            const std::vector<GpuPolyInst> prog_horner = {
                {GpuPolyOp::LOAD_PRIV, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 1U, ExtField::zero()},
                {GpuPolyOp::MUL, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 2U, ExtField::zero()},
                {GpuPolyOp::MUL, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PUB, 1U, ExtField::zero()},
                {GpuPolyOp::SUB, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 1U, ExtField::zero()},
                {GpuPolyOp::SUB, 0U, ExtField::zero()},
                {GpuPolyOp::SQUARE, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PUB, 1U, ExtField::zero()},
                {GpuPolyOp::ADD, 0U, ExtField::zero()},
                {GpuPolyOp::HORNER_STEP, 0U, eta},
            };
            const std::array<uint32_t, 4> s14 = {1U, 2U, 3U, 4U};
            // Pure-Fp Horner (pub[0] unused in prog_horner -> test both with only Fp pub AND with Ext gpu_eq pub!)
            const std::array<cuda::GpuZeroCheckColInput, 1> pub_fp_only = {pub_in[1]};
            std::vector<GpuPolyInst> prog_horner_pub0 = prog_horner;
            for (auto& ins : prog_horner_pub0) {
                if (ins.op == GpuPolyOp::LOAD_PUB) ins.arg = 0U;
            }
            run_zc_parity(kEll, 3U, true, priv_in, pub_fp_only, prog_horner_pub0, tau, s14, false);
            {
                cuda::ScopedGpuTreeDataCache zc_cache;
                ARCHZKP_CHECK(zc_cache.try_cache_fp(p0, 0ULL));
                ARCHZKP_CHECK(zc_cache.try_cache_fp(p1, 0ULL));
                ARCHZKP_CHECK(zc_cache.try_cache_fp(b1, 0ULL));
                run_zc_parity(kEll, 3U, true, priv_in, pub_fp_only, prog_horner_pub0, tau, s14, false);
            }
            // Also test SUM mode (is_eq_mode = false, pure Fp) with broadcast col
            const std::vector<GpuPolyInst> prog_sum = {
                {GpuPolyOp::LOAD_PRIV, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 2U, ExtField::zero()},
                {GpuPolyOp::MUL, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 1U, ExtField::zero()},
                {GpuPolyOp::ADD, 0U, ExtField::zero()},
            };
            run_zc_parity(kEll, 2U, false, priv_in, {}, prog_sum, {}, s14, false);

            // Also test ExtField program using GPU eq_point pub col + full-domain Ext col
            std::vector<ExtField> pe0(kN);
            for (size_t i = 0; i < kN; ++i) pe0[i] = make_ext(150000ULL + i);
            std::array<cuda::GpuZeroCheckColInput, 2> priv_ext = {{
                {kFullMask, false, {}, pe0, false, {}},
                {kBcastMask, true, p2, {}, false, {}},
            }};
            const std::vector<GpuPolyInst> prog_ext = {
                {GpuPolyOp::LOAD_PRIV, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PUB, 0U, ExtField::zero()},
                {GpuPolyOp::MUL, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 1U, ExtField::zero()},
                {GpuPolyOp::ADD, 0U, ExtField::zero()},
            };
            run_zc_parity(kEll, 2U, true, priv_ext, pub_in, prog_ext, tau, s14, false);
        }

        // 3b. Multi-strip ZeroCheck parity (ell = 21 -> 2M elems > kZcStripElems = 1M, both uncached and cached!)
        {
            constexpr uint32_t kEll = 21U;
            constexpr size_t kN = size_t(1) << kEll;
            constexpr uint64_t kFullMask = (1ULL << kEll) - 1ULL;
            std::vector<Fp> a(kN), b(kN);
            for (size_t i = 0; i < kN; ++i) {
                a[i] = Fp::from_raw_unchecked((i * 2654435761ULL + 1ULL) % 65537ULL);
                b[i] = Fp::from_raw_unchecked((i * 2246822519ULL + 9ULL) % 65537ULL);
            }
            std::vector<ExtField> tau(kEll);
            for (uint32_t r = 0U; r < kEll; ++r) tau[r] = make_ext(210000ULL + r);
            std::array<cuda::GpuZeroCheckColInput, 2> priv_2m = {{
                {kFullMask, true, a, {}, false, {}},
                {kFullMask, true, b, {}, false, {}},
            }};
            const std::vector<GpuPolyInst> prog_2m = {
                {GpuPolyOp::LOAD_PRIV, 0U, ExtField::zero()},
                {GpuPolyOp::LOAD_PRIV, 1U, ExtField::zero()},
                {GpuPolyOp::MUL, 0U, ExtField::zero()},
            };
            const std::array<uint32_t, 2> s12 = {1U, 2U};
            run_zc_parity(kEll, 2U, true, priv_2m, {}, prog_2m, tau, s12, true);
            {
                cuda::ScopedGpuTreeDataCache cache_2m;
                ARCHZKP_CHECK(cache_2m.try_cache_fp(a, 0ULL));
                ARCHZKP_CHECK(cache_2m.try_cache_fp(b, 0ULL));
                run_zc_parity(kEll, 2U, true, priv_2m, {}, prog_2m, tau, s12, false);
            }
        }
    }

    cuda::cuda_iop_release_scratch();
    std::cout << "  [OK] CUDA rebuilt=0..4 LogUp-GKR & stream_rounds=0..4 ZeroCheck bit-exact parity + poles passed\n"
              << std::flush;
}
#endif

}  // namespace

int main() {
    std::cout << "[RUN] test_m3_iop_logupgkr_gadgets (CUDA available=" << (is_cuda_available() ? "yes" : "no") << ")\n";

    test_gruen_zerocheck_all_modes_and_lazy_broadcast();
    test_logup_gkr_batched_multi_column_and_poles();
    test_authfold_2axis_and_sumbridge();
    test_sat_round_shift12_boundaries_attacks_and_cuda_parity();
    test_audit_regressions_m3();
    test_round1_iop_audit_regressions();
#if defined(ARCHZKP_CUDA_ENABLED)
    test_cuda_rebuilt_gkr_and_streamed_zerocheck_parity();
#endif

    std::cout << "[PASS] test_m3_iop_logupgkr_gadgets\n";
    return 0;
}
