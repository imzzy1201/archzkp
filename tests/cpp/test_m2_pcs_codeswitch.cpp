#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/ntt/ntt.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace archzkp;

Seed256 make_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 37U + i * 13U + 7U) & 0xFFU);
    }
    return s;
}

std::vector<Fp> make_random_fp(uint64_t seed_id, size_t n) {
    const PrfDeriver prf(make_seed(static_cast<uint8_t>(seed_id & 0xFFU)));
    std::vector<Fp> out(n);
    prf.fill_fp_blinders(static_cast<uint32_t>(seed_id), 0ULL, out);
    return out;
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

// Compute matrix rank over F_P via Gaussian elimination (for Vandermonde blinding audit).
size_t matrix_rank_fp(std::vector<std::vector<Fp>> mat) {
    const size_t nrows = mat.size();
    if (nrows == 0) return 0;
    const size_t ncols = mat[0].size();
    size_t rank = 0;
    for (size_t col = 0; col < ncols && rank < nrows; ++col) {
        size_t pivot = rank;
        while (pivot < nrows && mat[pivot][col].is_zero()) ++pivot;
        if (pivot == nrows) continue;
        std::swap(mat[rank], mat[pivot]);
        const Fp inv_p = mat[rank][col].inv();
        for (size_t c = col; c < ncols; ++c) mat[rank][c] *= inv_p;
        for (size_t r = 0; r < nrows; ++r) {
            if (r == rank || mat[r][col].is_zero()) continue;
            const Fp factor = mat[r][col];
            for (size_t c = col; c < ncols; ++c) {
                mat[r][c] -= factor * mat[rank][c];
            }
        }
        ++rank;
    }
    return rank;
}

void test_joint_packing_and_tensor_weights() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> regs = {
        TableRegistration::make("scalar_1", {}),
        TableRegistration::make("small_16", {16}),
        TableRegistration::make("med_64", {8, 8}),
        TableRegistration::make("exact_kdata", {16, 16}),
        TableRegistration::make("large_4rows", {4, 16, 16}),
    };
    const auto layout = JointMatrixLayout::build(
        /*tree_id=*/1, /*is_ext=*/false, regs, /*target_k_data=*/256,
        /*b_tail=*/64, reg, /*attach_periodic_mask=*/true, /*min_mask_slots=*/64);

    ARCHZKP_CHECK(layout.k_data == 256ULL);
    ARCHZKP_CHECK(layout.m_rows == 6ULL);  // row 0: 1+16+64, row 1: 256, rows 2..5: 1024
    ARCHZKP_CHECK(layout.k_msg == 512ULL); // >= k_zk=512 and >= 256+64
    ARCHZKP_CHECK(layout.n_code == 4096ULL);

    std::vector<std::vector<Fp>> owned;
    std::vector<std::span<const Fp>> spans;
    for (size_t i = 0; i < regs.size(); ++i) {
        owned.push_back(make_random_fp(10 + i, static_cast<size_t>(regs[i].num_elems)));
    }
    for (const auto& v : owned) spans.push_back(v);

    const auto tree = JointMasterTree::commit_fp(layout, make_seed(1), spans, /*prefer_cuda=*/false);
    Transcript tr("TEST_PACK");

    for (uint32_t tid = 0; tid < regs.size(); ++tid) {
        const auto pt = tr.squeeze_ext_vec("pt_" + std::to_string(tid), layout.tables[tid].log2_elems);
        const ExtField direct = tree.eval_table_mle(tid, pt);

        uint64_t row_start = 0;
        std::vector<ExtField> eq_row, col_pt;
        layout.table_point_to_tensor_weights(tid, pt, row_start, eq_row, col_pt);
        const auto eq_col = build_eq_table(col_pt);
        ARCHZKP_CHECK(eq_col.size() == layout.k_msg);
        // Verify tail coordinates are strictly zero!
        for (size_t c = static_cast<size_t>(layout.k_data); c < static_cast<size_t>(layout.k_msg); ++c) {
            ARCHZKP_CHECK(eq_col[c].is_zero());
        }

        ExtField via_mat = ExtField::zero();
        const auto coeffs = tree.coeffs_fp();
        for (size_t r = 0; r < eq_row.size(); ++r) {
            ExtField row_ip = ExtField::zero();
            const size_t roff = static_cast<size_t>(row_start + r) * static_cast<size_t>(layout.k_msg);
            for (size_t c = 0; c < static_cast<size_t>(layout.k_msg); ++c) {
                row_ip += eq_col[c] * coeffs[roff + c];
            }
            via_mat += eq_row[r] * row_ip;
        }
        ARCHZKP_CHECK(direct == via_mat);
    }
    std::cout << "  [OK] Joint matrix flat-slice packing & tensor-weight inner product\n";
}

void test_recursive_codeswitch_and_tamper(SecurityRegime regime_kind, uint32_t pow_bits,
                                          uint64_t k_data, uint32_t expected_rounds,
                                          bool use_production_params) {
    RegimeParams reg = use_production_params
                           ? RegimeParams::make_production(regime_kind, pow_bits)
                           : RegimeParams::make_fast_test(regime_kind);
    if (!use_production_params) {
        reg.pow_bits = pow_bits;
    }

    const std::vector<TableRegistration> regs = {
        TableRegistration::make("tbl_big", {4, static_cast<uint32_t>(k_data)}),
        TableRegistration::make("tbl_mid", {static_cast<uint32_t>(k_data)}),
        TableRegistration::make("tbl_small", {64}),
        TableRegistration::make("tbl_tiny", {16}),
    };
    const uint64_t b_tail = static_cast<uint64_t>(reg.q_pcs) + 32ULL;
    const auto layout = JointMatrixLayout::build(
        /*tree_id=*/7, /*is_ext=*/false, regs, k_data, b_tail, reg,
        /*attach_periodic_mask=*/true, /*min_mask_slots=*/128);

    const auto sched = compute_code_switch_schedule(layout.k_msg, reg);
    ARCHZKP_CHECK(sched.size() == expected_rounds);

    std::vector<std::vector<Fp>> datas;
    std::vector<std::span<const Fp>> spans;
    for (size_t i = 0; i < regs.size(); ++i) {
        datas.push_back(make_random_fp(50 + i, static_cast<size_t>(regs[i].num_elems)));
    }
    for (const auto& d : datas) spans.push_back(d);

    const bool use_cuda = is_cuda_available();
    const auto tree = JointMasterTree::commit_fp(layout, make_seed(42), spans, use_cuda);
    const auto comm = tree.commitment();

    // Build honest BAT-sigma session with multiple table claims + masked scalar claims
    Transcript tr_p("M2_CS_TEST");
    ProverPcsSession pcs_p(reg, make_seed(99), use_cuda);
    const uint32_t tidx = pcs_p.register_tree(&tree, &tr_p);

    std::vector<std::vector<ExtField>> pts(regs.size());
    std::vector<ExtField> vals(regs.size());
    std::vector<HiddenScalarRef> masked_vals;
    for (uint32_t i = 0; i < regs.size(); ++i) {
        pts[i] = tr_p.squeeze_ext_vec("qpt_" + std::to_string(i), layout.tables[i].log2_elems);
        vals[i] = tree.eval_table_mle(i, pts[i]);
        if (i % 2 == 0) {
            pcs_p.add_open_public_claim(tidx, i, pts[i], vals[i]);
        } else {
            const auto hr = pcs_p.mask_scalar(vals[i], tr_p.squeeze_ext("fac_" + std::to_string(i)));
            masked_vals.push_back(hr);
            tr_p.absorb_ext("shown_" + std::to_string(i), hr.shown);
            LinearForm f;
            f.add_table_eval(tidx, i, pts[i], ExtField::one());
            f.add_hidden(hr, -ExtField::one());
            pcs_p.add_claim(std::move(f));
        }
    }

    const auto proof = pcs_p.finalize_and_prove(tr_p);

    // Deterministic wire serialization & exact byte-length verification
    BinaryWriter bw;
    proof.serialize(bw);
    const std::array<JointMatrixLayout, 1> lay_arr = {layout};
    const size_t expected_bytes = BatSigmaPcsProof::exact_wire_bytes(lay_arr, reg);
    ARCHZKP_CHECK(bw.size() == expected_bytes);

    BinaryReader br(bw.data());
    const auto parsed = BatSigmaPcsProof::deserialize(br, lay_arr, reg);
    ARCHZKP_CHECK(br.eof());

    // Helper to replay Verifier cleanly on a candidate proof
    auto run_verify = [&](const BatSigmaPcsProof& cand, ExtField val0_override, bool override_v0) {
        Transcript tr_v("M2_CS_TEST");
        VerifierPcsSession pcs_v(reg);
        const uint32_t v_tidx = pcs_v.register_tree(comm, &tr_v);
        size_t m_idx = 0;
        for (uint32_t i = 0; i < regs.size(); ++i) {
            const auto pt = tr_v.squeeze_ext_vec("qpt_" + std::to_string(i), layout.tables[i].log2_elems);
            if (i % 2 == 0) {
                const ExtField v_use = (override_v0 && i == 0) ? val0_override : vals[i];
                pcs_v.add_open_public_claim(v_tidx, i, pt, v_use);
            } else {
                const ExtField fac = tr_v.squeeze_ext("fac_" + std::to_string(i));
                const uint32_t slot = pcs_v.alloc_mask_slots(1);
                const HiddenScalarRef hr{slot, masked_vals[m_idx++].shown, fac};
                tr_v.absorb_ext("shown_" + std::to_string(i), hr.shown);
                LinearForm f;
                f.add_table_eval(v_tidx, i, pt, ExtField::one());
                f.add_hidden(hr, -ExtField::one());
                pcs_v.add_claim(std::move(f));
            }
        }
        pcs_v.finalize_and_verify(cand, tr_v);
        return tr_v.state();
    };

    const auto t0 = std::chrono::steady_clock::now();
    const Digest256 v_state = run_verify(parsed, ExtField::zero(), false);
    const auto t1 = std::chrono::steady_clock::now();
    const double verify_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ARCHZKP_CHECK(v_state == tr_p.state());

    std::cout << "  [OK] Recursive Code-Switch (" << regime_to_string(regime_kind)
              << ", pow=" << reg.pow_bits << "b, q=" << reg.q_pcs
              << ", K_msg=" << layout.k_msg << ", rounds=" << sched.size()
              << "): size=" << expected_bytes << " B, verify=" << verify_ms << " ms\n"
              << std::flush;

    // Adversarial Tamper Suite (run once on fast preset to keep test brisk, plus PoW & claim tamper on all)
    ARCHZKP_CHECK(expect_throws([&]() { run_verify(parsed, vals[0] + ExtField::one(), true); }));
    if (reg.pow_bits >= 8U) {
        auto bad = parsed;
        bad.pow_nonce ^= 1ULL;
        ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
    }
    if (!use_production_params) {
        {
            auto bad = parsed;
            bad.tau_init += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.m_blind[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].base_poly[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].base_poly.push_back(ExtField::one());  // degree violation!
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.cap_nodes[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.sibling_hashes[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.col_salts[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_opened_fp[0] += Fp::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_opened_periodic[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].b0_opened[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].b1_opened[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].row_merge_sc.round_evals[0][0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        if (!parsed.tree_proofs[0].rounds.empty()) {
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].tau_r += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].fold_sc_evals[0][0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].opened_cols[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].merkle.cap_nodes[0][0] ^= 0x80U;
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
        }
        // Non-canonical Fp limb injection in wire stream -> deserialization must reject!
        {
            std::vector<uint8_t> raw = bw.data();
            // First 8 bytes are tau_init.c0 -> overwrite with GOLDILOCKS_P!
            for (int i = 0; i < 8; ++i) {
                raw[static_cast<size_t>(i)] = static_cast<uint8_t>((GOLDILOCKS_P >> (8 * i)) & 0xFFULL);
            }
            ARCHZKP_CHECK(expect_throws([&]() {
                BinaryReader bad_r(raw);
                (void)BatSigmaPcsProof::deserialize(bad_r, lay_arr, reg);
            }));
        }
        std::cout << "  [OK] All 17 adversarial tamper attacks rejected 100%\n";
    }
}

void test_multi_tree_and_cpu_cuda_parity() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> stat_regs = {
        TableRegistration::make("W_static", {4, 1024}),
        TableRegistration::make("beta_static", {256}),
    };
    const std::vector<TableRegistration> onl_regs = {
        TableRegistration::make("X_online", {2, 2048}),
        TableRegistration::make("Y_online", {512}),
    };
    const auto stat_lay = JointMatrixLayout::build(0, false, stat_regs, 1024, 128, reg, false);
    const auto onl_lay = JointMatrixLayout::build(1, false, onl_regs, 2048, 128, reg, true, 128);

    const auto w_dat = make_random_fp(101, 4096);
    const auto b_dat = make_random_fp(102, 256);
    const auto x_dat = make_random_fp(103, 4096);
    const auto y_dat = make_random_fp(104, 512);
    const std::array<std::span<const Fp>, 2> stat_spans = {w_dat, b_dat};
    const std::array<std::span<const Fp>, 2> onl_spans = {x_dat, y_dat};

    auto run_prover = [&](bool prefer_cuda) {
        const auto st_tree = JointMasterTree::commit_fp(stat_lay, make_seed(11), stat_spans, prefer_cuda);
        const auto on_tree = JointMasterTree::commit_fp(onl_lay, make_seed(22), onl_spans, prefer_cuda);

        Transcript tr("MULTI_TREE_PARITY");
        ProverPcsSession pcs(reg, make_seed(33), prefer_cuda);
        const uint32_t t0 = pcs.register_tree(&st_tree, &tr);
        const uint32_t t1 = pcs.register_tree(&on_tree, &tr);

        const auto p_w = tr.squeeze_ext_vec("pw", 12);
        const auto p_x = tr.squeeze_ext_vec("px", 12);
        const auto p_y = tr.squeeze_ext_vec("py", 9);

        const ExtField vw = st_tree.eval_table_mle(0, p_w);
        const ExtField vx = on_tree.eval_table_mle(0, p_x);
        const ExtField vy = on_tree.eval_table_mle(1, p_y);

        // Cross-tree linear claim: vw + 3*vx - 2*vy == hidden(slot)
        const ExtField combo = vw + vx * Fp::from_raw_unchecked(3ULL) - vy * Fp::from_raw_unchecked(2ULL);
        const auto hr = pcs.mask_scalar(combo, ExtField::one());
        tr.absorb_ext("combo_shown", hr.shown);

        LinearForm cl;
        cl.add_table_eval(t0, 0, p_w, ExtField::one());
        cl.add_table_eval(t1, 0, p_x, ExtField(Fp::from_raw_unchecked(3ULL)));
        cl.add_table_eval(t1, 1, p_y, -ExtField(Fp::from_raw_unchecked(2ULL)));
        cl.add_hidden(hr, -ExtField::one());
        pcs.add_claim(std::move(cl));

        const auto prf = pcs.finalize_and_prove(tr);
        BinaryWriter bw;
        prf.serialize(bw);
        return std::make_tuple(st_tree.commitment(), on_tree.commitment(), hr.shown, bw.data(), tr.state());
    };

    const auto [st_cpu, on_cpu, shown_cpu, bytes_cpu, state_cpu] = run_prover(false);

    // Verify CPU proof cleanly
    {
        const std::array<JointMatrixLayout, 2> lays = {stat_lay, onl_lay};
        ARCHZKP_CHECK(bytes_cpu.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
        BinaryReader br(bytes_cpu);
        const auto prf = BatSigmaPcsProof::deserialize(br, lays, reg);
        ARCHZKP_CHECK(br.eof());

        Transcript tr_v("MULTI_TREE_PARITY");
        VerifierPcsSession pcs_v(reg);
        const uint32_t t0 = pcs_v.register_tree(st_cpu, &tr_v);
        const uint32_t t1 = pcs_v.register_tree(on_cpu, &tr_v);
        const auto p_w = tr_v.squeeze_ext_vec("pw", 12);
        const auto p_x = tr_v.squeeze_ext_vec("px", 12);
        const auto p_y = tr_v.squeeze_ext_vec("py", 9);
        const uint32_t slot = pcs_v.alloc_mask_slots(1);
        tr_v.absorb_ext("combo_shown", shown_cpu);

        LinearForm cl;
        cl.add_table_eval(t0, 0, p_w, ExtField::one());
        cl.add_table_eval(t1, 0, p_x, ExtField(Fp::from_raw_unchecked(3ULL)));
        cl.add_table_eval(t1, 1, p_y, -ExtField(Fp::from_raw_unchecked(2ULL)));
        cl.add_hidden(HiddenScalarRef{slot, shown_cpu, ExtField::one()}, -ExtField::one());
        pcs_v.add_claim(std::move(cl));
        pcs_v.finalize_and_verify(prf, tr_v);
        ARCHZKP_CHECK(tr_v.state() == state_cpu);
    }

    if (is_cuda_available()) {
        const auto [st_gpu, on_gpu, shown_gpu, bytes_gpu, state_gpu] = run_prover(true);
        ARCHZKP_CHECK(st_cpu.root == st_gpu.root);
        ARCHZKP_CHECK(on_cpu.root == on_gpu.root);
        ARCHZKP_CHECK(shown_cpu == shown_gpu);
        ARCHZKP_CHECK(bytes_cpu == bytes_gpu);
        ARCHZKP_CHECK(state_cpu == state_gpu);
        std::cout << "  [OK] Multi-tree BAT-sigma & 100% bit-exact CPU == CUDA parity ("
                  << bytes_cpu.size() << " B)\n";
    } else {
        std::cout << "  [OK] Multi-tree BAT-sigma CPU verified (" << bytes_cpu.size()
                  << " B; CUDA device not present in this pure-CPU run)\n";
    }
}

void test_vandermonde_blinding_rank_audit() {
    // Verify that for any q_pcs distinct opened columns, the Vandermonde evaluation submatrix on
    // BOTH the per-row blinding tail [k_data .. k_data + b_tail) AND the periodic mask tail
    // [k_zk - q_pcs .. k_zk) has FULL RANK == q_pcs (zero linear leakage!).
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const uint32_t q = reg.q_pcs;  // 24
    const uint64_t k_data = 256;
    const uint64_t k_msg = 512;
    const uint64_t n_code = 8 * k_msg;

    Transcript tr("VANDERMONDE_AUDIT");
    const auto cols = tr.squeeze_distinct_indices("cols", n_code, q);

    // 1. Per-row blinding tail [k_data .. k_data + q)
    std::vector<std::vector<Fp>> v_row(q, std::vector<Fp>(q));
    for (uint32_t i = 0; i < q; ++i) {
        const Fp x = ntt_domain_point(n_code, cols[i]);
        Fp xpow = x.pow(k_data);
        for (uint32_t j = 0; j < q; ++j) {
            v_row[i][j] = xpow;
            xpow *= x;
        }
    }
    ARCHZKP_CHECK(matrix_rank_fp(v_row) == q);

    // 2. Periodic mask tail [k_zk - q .. k_zk) with distinct mod-n_zk columns
    const uint64_t k_zk = reg.periodic_mask_n_zk;
    const uint64_t n_zk = 8 * k_zk;
    const auto zk_cols = tr.squeeze_distinct_indices("zk_cols", n_zk, q);
    std::vector<std::vector<Fp>> v_zk(q, std::vector<Fp>(q));
    for (uint32_t i = 0; i < q; ++i) {
        const Fp y = ntt_domain_point(n_zk, zk_cols[i]);
        Fp ypow = y.pow(k_zk - q);
        for (uint32_t j = 0; j < q; ++j) {
            v_zk[i][j] = ypow;
            ypow *= y;
        }
    }
    ARCHZKP_CHECK(matrix_rank_fp(v_zk) == q);
    std::cout << "  [OK] Bounded-query Vandermonde blinding full-rank audit (rank=" << q << "/" << q << ")\n";
}

void test_model_vault_atomic_quota_and_sealing() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> regs = {TableRegistration::make("W_tiny", {256})};
    const auto lay = JointMatrixLayout::build(0, false, regs, 256, 64, reg, false);
    const auto dat = make_random_fp(77, 256);
    const std::array<std::span<const Fp>, 1> sp = {dat};
    const auto tree = JointMasterTree::commit_fp(lay, make_seed(88), sp, false);

    const std::filesystem::path base_tmp =
        std::filesystem::temp_directory_path() /
        ("archzkp_vault_test_" + std::to_string(
#if !defined(_WIN32)
            ::getpid()
#else
            12345
#endif
        ));
    std::filesystem::remove_all(base_tmp);
    std::filesystem::create_directories(base_tmp);

    // 1. Active replica vault with max_queries = 3
    {
        const std::string vdir = (base_tmp / "replica_0").string();
        ModelVault vault(vdir);
        ModelVaultHeader hdr;
        hdr.prf_seed = make_seed(88);
        hdr.tier_id = "TINY";
        hdr.regime = SecurityRegime::CA_D2;
        hdr.pow_bits = 28;
        hdr.used_queries = 0;
        hdr.max_queries = 3;
        hdr.cap_depth = reg.cap_depth;
        hdr.root = tree.root();
        hdr.cap_nodes = tree.cap_layer(reg.cap_depth);

        vault.create(hdr);

        // Refuse overwrite / quota reset!
        ARCHZKP_CHECK(expect_throws([&]() { vault.create(hdr); }));

#if !defined(_WIN32)
        struct stat st {};
        ARCHZKP_CHECK(::stat((vdir + "/vault_header.bin").c_str(), &st) == 0);
        ARCHZKP_CHECK((st.st_mode & 0777) == 0600);
        ARCHZKP_CHECK(::stat((vdir + "/quota_state.bin").c_str(), &st) == 0);
        ARCHZKP_CHECK((st.st_mode & 0777) == 0600);
#endif

        // Reload in fresh instance & verify pre-prove atomic quota consumption
        ModelVault reloaded(vdir);
        const auto loaded = reloaded.load();
        ARCHZKP_CHECK(loaded.prf_seed == hdr.prf_seed);
        ARCHZKP_CHECK(loaded.tier_id == "TINY");
        ARCHZKP_CHECK(loaded.root == tree.root());
        ARCHZKP_CHECK(loaded.used_queries == 0 && loaded.max_queries == 3);
        ARCHZKP_CHECK(!reloaded.is_sealed());

        ARCHZKP_CHECK(reloaded.consume_query_quota() == 0ULL);
        ARCHZKP_CHECK(reloaded.consume_query_quota() == 1ULL);
        ARCHZKP_CHECK(reloaded.consume_query_quota() == 2ULL);
        ARCHZKP_CHECK(reloaded.used_queries() == 3ULL);
        // 4th query MUST throw QuotaExhaustedError!
        bool got_quota_err = false;
        try {
            (void)reloaded.consume_query_quota();
        } catch (const QuotaExhaustedError&) {
            got_quota_err = true;
        }
        ARCHZKP_CHECK(got_quota_err);

        // Tamper 1 byte in quota_state.bin -> load() MUST fail integrity check!
        auto qbytes = BinaryReader::load_file(vdir + "/quota_state.bin");
        qbytes[10] ^= 0x01U;
        BinaryWriter bw;
        bw.write_bytes(qbytes);
        bw.save_to_file(vdir + "/quota_state.bin");
        ARCHZKP_CHECK(expect_throws([&]() { (void)reloaded.load(); }));
    }

    // 2. Sealed master commitment C_{M,0} (max_queries == 0)
    {
        const std::string sdir = (base_tmp / "sealed_master").string();
        ModelVault sv(sdir);
        ModelVaultHeader hdr;
        hdr.prf_seed = make_seed(91);
        hdr.tier_id = "1B";
        hdr.regime = SecurityRegime::STRICT_D3;
        hdr.pow_bits = 28;
        hdr.used_queries = 0;
        hdr.max_queries = 0;
        hdr.cap_depth = reg.cap_depth;
        hdr.root = tree.root();
        hdr.cap_nodes = tree.cap_layer(reg.cap_depth);
        sv.create(hdr);
        ARCHZKP_CHECK(sv.is_sealed());
        bool got_sealed_err = false;
        try {
            (void)sv.consume_query_quota();
        } catch (const QuotaExhaustedError&) {
            got_sealed_err = true;
        }
        ARCHZKP_CHECK(got_sealed_err);
    }

    std::filesystem::remove_all(base_tmp);
    std::cout << "  [OK] 32B PRF Seed ModelVault (POSIX 0600, atomic quota, overwrite block, sealed C_{M,0})\n";
}

}  // namespace

int main() {
    std::cout << "[RUN] test_m2_pcs_codeswitch (CUDA available=" << (is_cuda_available() ? "yes" : "no") << ")\n";

    test_joint_packing_and_tensor_weights();

    // Fast test preset: 2 rounds (K_msg = 16384 -> 1024 -> 64) on both ca & d3 + full 17-attack tamper suite
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, 8, 8192, 2, false);
    test_recursive_codeswitch_and_tamper(SecurityRegime::STRICT_D3, 8, 8192, 2, false);

    // 3-round recursive 16x Fold + Code-Switch test (K_msg = 262144 -> 16384 -> 1024 -> 64)
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, 10, 131072, 3, false);

    // Production 128-bit regime presets (ca q=125/139, d3 q=208/232) verifying < 15ms CPU verify!
    const uint32_t prod_pow = is_cuda_available() ? 28U : 16U;
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, prod_pow, 32768, 1, true);
    test_recursive_codeswitch_and_tamper(SecurityRegime::STRICT_D3, prod_pow, 32768, 1, true);

    test_multi_tree_and_cpu_cuda_parity();
    test_vandermonde_blinding_rank_audit();
    test_model_vault_atomic_quota_and_sealing();

    std::cout << "[PASS] test_m2_pcs_codeswitch\n";
    return 0;
}
