#include "archzkp/common/luts.hpp"
#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace archzkp;

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char* env_name, const char* value) : name(env_name) {
        if (const char* cur = std::getenv(env_name); cur != nullptr) {
            had_prev = true;
            prev_val = cur;
        }
        set_raw(value);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            set_raw(prev_val.c_str());
        } else {
            unset_raw();
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    void set_raw(const char* v) const {
#if defined(_WIN32)
        (void)_putenv_s(name.c_str(), v ? v : "");
#else
        (void)::setenv(name.c_str(), v ? v : "", 1);
#endif
    }

    void unset_raw() const {
#if defined(_WIN32)
        (void)_putenv_s(name.c_str(), "");
#else
        (void)::unsetenv(name.c_str());
#endif
    }
};

void pack_int20_to_3b(int32_t w, uint8_t* dst) {
    ARCHZKP_CHECK(w >= INT20_MIN && w <= INT20_MAX);
    const uint32_t u = static_cast<uint32_t>(w);
    dst[0] = static_cast<uint8_t>(u & 0xFFU);
    dst[1] = static_cast<uint8_t>((u >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((u >> 16U) & 0xFFU);
}

void test_isqrt_and_pack() {
    const uint64_t cases[] = {
        0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 15ULL, 16ULL, 17ULL,
        (1ULL << 30) - 1ULL, (1ULL << 30), (1ULL << 30) + 1ULL,
        (1ULL << 50) - 1ULL, (1ULL << 50), (1ULL << 50) + 1ULL,
        (1ULL << 61) + 123456789ULL,
        std::numeric_limits<uint64_t>::max() - 1ULL,
        std::numeric_limits<uint64_t>::max(),
    };
    for (uint64_t x : cases) {
        const uint64_t r = isqrt_u64(x);
        const __uint128_t r2 = static_cast<__uint128_t>(r) * static_cast<__uint128_t>(r);
        const __uint128_t rp1_2 = static_cast<__uint128_t>(r + 1ULL) * static_cast<__uint128_t>(r + 1ULL);
        ARCHZKP_CHECK(r2 <= static_cast<__uint128_t>(x));
        ARCHZKP_CHECK(static_cast<__uint128_t>(x) < rp1_2);
    }

    const int32_t w_cases[] = {
        static_cast<int32_t>(INT20_MIN),
        static_cast<int32_t>(INT20_MIN + 1),
        -65536, -65535, -256, -255, -1, 0, 1, 255, 256, 65535, 65536,
        static_cast<int32_t>(INT20_MAX - 1),
        static_cast<int32_t>(INT20_MAX),
    };
    for (int32_t w : w_cases) {
        uint8_t b[3];
        pack_int20_to_3b(w, b);
        ARCHZKP_CHECK(unpack_i24_3bytes(b) == w);
    }
    std::cout << "[PASS] isqrt_u64 & 3-byte int20 pack/unpack exactness\n";
}

void test_imma_gemm_3x3() {
    if (!cuda_vm_available()) {
        std::cout << "[SKIP] test_imma_gemm_3x3 (no CUDA GPU available)\n";
        return;
    }

    auto run_case = [](uint32_t M, uint32_t N, uint32_t K, uint32_t seed, bool extreme_corners) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int32_t> dist_x(static_cast<int32_t>(INT24_MIN), static_cast<int32_t>(INT24_MAX));
        std::uniform_int_distribution<int32_t> dist_w(static_cast<int32_t>(INT20_MIN), static_cast<int32_t>(INT20_MAX));

        const int32_t x_corners[] = {
            static_cast<int32_t>(INT24_MIN), static_cast<int32_t>(INT24_MAX),
            -65536, -256, -1, 0, 1, 255, 256, 65535, 65536
        };
        const int32_t w_corners[] = {
            static_cast<int32_t>(INT20_MIN), static_cast<int32_t>(INT20_MAX),
            -65536, -256, -1, 0, 1, 255, 256, 65535, 65536
        };

        std::vector<int32_t> A(static_cast<size_t>(M) * K);
        std::vector<int32_t> B_ref(static_cast<size_t>(K) * N);
        std::vector<uint8_t> B_pack(static_cast<size_t>(K) * N * 3ULL);
        for (size_t i = 0; i < A.size(); ++i) {
            A[i] = extreme_corners ? x_corners[rng() % 11] : dist_x(rng);
        }
        for (size_t i = 0; i < B_ref.size(); ++i) {
            B_ref[i] = extreme_corners ? w_corners[rng() % 11] : dist_w(rng);
            pack_int20_to_3b(B_ref[i], B_pack.data() + i * 3ULL);
        }

        std::vector<int64_t> C_cpu(static_cast<size_t>(M) * N, 0LL);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                int64_t acc = 0LL;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<int64_t>(A[static_cast<size_t>(m) * K + k]) *
                           static_cast<int64_t>(B_ref[static_cast<size_t>(k) * N + n]);
                }
                C_cpu[static_cast<size_t>(m) * N + n] = acc;
            }
        }

        std::vector<int64_t> C_gpu(static_cast<size_t>(M) * N, 0LL);
        CudaVmEngine::test_imma_gemm_exact(A.data(), B_pack.data(), C_gpu.data(), M, N, K);

        for (size_t i = 0; i < C_cpu.size(); ++i) {
            if (C_cpu[i] != C_gpu[i]) {
                std::cerr << "IMMA GEMM mismatch at idx=" << i
                          << " cpu=" << C_cpu[i] << " gpu=" << C_gpu[i] << "\n";
                ARCHZKP_CHECK(C_cpu[i] == C_gpu[i]);
            }
        }
    };

    run_case(16, 16, 16, 101, false);
    run_case(1, 128, 128, 202, false);
    run_case(37, 43, 128, 303, false);
    run_case(32, 128, 256, 404, true);   // Extreme INT24_MIN/MAX x INT20_MIN/MAX corners

    // L-4: Edge cases M=0, N=0, K=0
    int64_t dummy_c[4] = {99, 99, 99, 99};
    CudaVmEngine::test_imma_gemm_exact(nullptr, nullptr, dummy_c, 0, 8, 16);
    CudaVmEngine::test_imma_gemm_exact(nullptr, nullptr, dummy_c, 8, 0, 16);
    CudaVmEngine::test_imma_gemm_exact(nullptr, nullptr, dummy_c, 2, 2, 0);
    ARCHZKP_CHECK(dummy_c[0] == 0 && dummy_c[1] == 0 && dummy_c[2] == 0 && dummy_c[3] == 0);
    std::cout << "[PASS] H100 3x3 mixed u8/s8 PTX IMMA GEMM bit-exactness (random + extreme INT24/INT20 + M/N/K=0)\n";
}

void assert_witness_equal(const BatchWitnessBus& a, const BatchWitnessBus& b, const std::string& tag) {
    ARCHZKP_CHECK(a.T == b.T);
    ARCHZKP_CHECK(a.K_pad == b.K_pad);
    ARCHZKP_CHECK(a.P_len == b.P_len);
    ARCHZKP_CHECK(a.R_len == b.R_len);
    ARCHZKP_CHECK(a.has_aux_tables == b.has_aux_tables);
    ARCHZKP_CHECK(a.tok == b.tok);
    ARCHZKP_CHECK(a.q_tok == b.q_tok);
    ARCHZKP_CHECK(a.r_tok == b.r_tok);
    ARCHZKP_CHECK(a.mu_chk == b.mu_chk);
    ARCHZKP_CHECK(a.win == b.win);
    ARCHZKP_CHECK(a.X == b.X);
    ARCHZKP_CHECK(a.wid_emb == b.wid_emb);
    ARCHZKP_CHECK(a.Y_emb == b.Y_emb);
    ARCHZKP_CHECK(a.Z_logit == b.Z_logit);
    ARCHZKP_CHECK(a.z_star == b.z_star);
    ARCHZKP_CHECK(a.delta_greedy == b.delta_greedy);
    if (a.has_aux_tables) {
        ARCHZKP_CHECK(a.Acc_lin == b.Acc_lin);
        ARCHZKP_CHECK(a.Q_lin == b.Q_lin);
        ARCHZKP_CHECK(a.Res_lin == b.Res_lin);
        ARCHZKP_CHECK(a.Z_lin == b.Z_lin);
        ARCHZKP_CHECK(a.Y_lin == b.Y_lin);
        ARCHZKP_CHECK(a.U_norm == b.U_norm);
        ARCHZKP_CHECK(a.U_eff == b.U_eff);
        ARCHZKP_CHECK(a.sigma_part == b.sigma_part);
        ARCHZKP_CHECK(a.Sigma_grp == b.Sigma_grp);
        ARCHZKP_CHECK(a.sigma_grp == b.sigma_grp);
        ARCHZKP_CHECK(a.h_half == b.h_half);
        ARCHZKP_CHECK(a.b_odd == b.b_odd);
        ARCHZKP_CHECK(a.r_inv == b.r_inv);
        ARCHZKP_CHECK(a.rem_inv == b.rem_inv);
        ARCHZKP_CHECK(a.r_slot == b.r_slot);
        ARCHZKP_CHECK(a.N_mid == b.N_mid);
        ARCHZKP_CHECK(a.Y_norm == b.Y_norm);
        ARCHZKP_CHECK(a.U_rope == b.U_rope);
        ARCHZKP_CHECK(a.q_rot == b.q_rot);
        ARCHZKP_CHECK(a.phi_rot == b.phi_rot);
        ARCHZKP_CHECK(a.lo_rot == b.lo_rot);
        ARCHZKP_CHECK(a.c_raw == b.c_raw);
        ARCHZKP_CHECK(a.s_raw == b.s_raw);
        ARCHZKP_CHECK(a.c_rot == b.c_rot);
        ARCHZKP_CHECK(a.s_rot == b.s_rot);
        ARCHZKP_CHECK(a.Y_rope == b.Y_rope);
        ARCHZKP_CHECK(a.U_gate == b.U_gate);
        ARCHZKP_CHECK(a.V_up == b.V_up);
        ARCHZKP_CHECK(a.S_silu == b.S_silu);
        ARCHZKP_CHECK(a.Y_swiglu == b.Y_swiglu);
        ARCHZKP_CHECK(a.Q_attn == b.Q_attn);
        ARCHZKP_CHECK(a.K_attn == b.K_attn);
        ARCHZKP_CHECK(a.V_attn == b.V_attn);
        ARCHZKP_CHECK(a.Q_hat == b.Q_hat);
        ARCHZKP_CHECK(a.M_win == b.M_win);
        ARCHZKP_CHECK(a.b_out == b.b_out);
        ARCHZKP_CHECK(a.d_in == b.d_in);
        ARCHZKP_CHECK(a.d_out == b.d_out);
        ARCHZKP_CHECK(a.S_qk == b.S_qk);
        ARCHZKP_CHECK(a.r_qk == b.r_qk);
        ARCHZKP_CHECK(a.m_max == b.m_max);
        ARCHZKP_CHECK(a.j_peak == b.j_peak);
        ARCHZKP_CHECK(a.u_diff == b.u_diff);
        ARCHZKP_CHECK(a.b_big == b.b_big);
        ARCHZKP_CHECK(a.u_idx == b.u_idx);
        ARCHZKP_CHECK(a.d_big == b.d_big);
        ARCHZKP_CHECK(a.raw_exp == b.raw_exp);
        ARCHZKP_CHECK(a.m_keep == b.m_keep);
        ARCHZKP_CHECK(a.E_attn == b.E_attn);
        ARCHZKP_CHECK(a.Z_attn == b.Z_attn);
        ARCHZKP_CHECK(a.Acc_attn == b.Acc_attn);
        ARCHZKP_CHECK(a.O_attn == b.O_attn);
        ARCHZKP_CHECK(a.rem_attn == b.rem_attn);
    }
    (void)tag;
}

// Build a self-contained valid TINY 1-layer Transformer in memory (exercising all 6 operator pools)
void build_builtin_tiny_fixture(StaticModelBundle& m, TokenizerSpec& tok) {
    const auto tier = TierConfig::get("TINY");
    const uint32_t D = tier.D;  // 16
    const auto& luts = PublicLuts::instance();

    tok.V_tok = 32U;
    tok.D = D;
    tok.B_tok = 2U;
    tok.B_V = 2U;
    tok.V_pad = 32U;
    tok.valid_vocab.assign(32U, 1U);
    tok.valid_vocab[29] = 0U;  // vocab hole
    tok.is_eos.assign(32U, 0U);
    tok.is_eos[1] = 1U;
    tok.tokenizer_digest = tok.compute_digest();

    m.protocol_version = PROTOCOL_VERSION;
    m.tier = tier;
    m.tokenizer_digest = tok.tokenizer_digest;

    m.active_drawer.assign(tier.S_cap, 0U);
    m.W_packed.assign(static_cast<size_t>(tier.R_cap) * D * D * 3ULL, 0U);
    m.is_real_emb.assign(tier.B_emb_max, 0U);
    m.dst_emb.assign(tier.B_emb_max, 1U);
    m.emb_base.assign(tier.B_emb_max, 0U);
    m.is_real_mm.assign(tier.I_mm, 0U);
    m.src_X.assign(tier.I_mm, 0U);
    m.acc_slot.assign(tier.I_mm, 0U);
    m.wid.assign(tier.I_mm, 0U);
    m.is_real_lin.assign(tier.N_lin, 0U);
    m.dst_lin.assign(tier.N_lin, 1U);
    m.res_en.assign(tier.N_lin, 0U);
    m.src_res.assign(tier.N_lin, 0U);
    m.fanin_lin.assign(tier.N_lin, 0U);
    m.beta.assign(static_cast<size_t>(tier.N_lin) * D, 0);
    m.is_real_norm.assign(tier.B_norm, 0U);
    m.src_norm.assign(tier.B_norm, 0U);
    m.dst_norm.assign(tier.B_norm, 1U);
    m.grp_id.assign(tier.B_norm, 31U);  // idle norm slots -> idle group 31
    m.valid_norm_col.assign(static_cast<size_t>(tier.B_norm) * D, 0U);
    m.gamma.assign(static_cast<size_t>(tier.B_norm) * D, 0);
    m.b_grp.assign(tier.G_norm, 0U);
    m.pivot_norm.assign(tier.G_norm, 1U);
    m.count_norm.assign(tier.G_norm, 0U);
    m.eff_dim.assign(tier.G_norm, 1U);
    m.m_dim.assign(tier.G_norm, 0U);
    m.eps_scaled.assign(tier.G_norm, 1ULL);
    m.num_scale.assign(tier.G_norm, luts.lookup_norm_scale(1U));
    m.is_real_rope.assign(tier.B_rope, 0U);
    m.src_rope.assign(tier.B_rope, 0U);
    m.dst_rope.assign(tier.B_rope, 1U);
    m.rope_amp.assign(tier.B_rope, 0U);
    m.Omega.assign(static_cast<size_t>(tier.B_rope) * (D / 2U), 0U);
    m.is_real_swiglu.assign(tier.B_swiglu, 0U);
    m.src_gate.assign(tier.B_swiglu, 0U);
    m.src_up.assign(tier.B_swiglu, 0U);
    m.dst_swiglu.assign(tier.B_swiglu, 1U);
    m.is_real_attn.assign(tier.B_attn, 0U);
    m.src_Q.assign(tier.B_attn, 0U);
    m.src_K.assign(tier.B_attn, 0U);
    m.src_V.assign(tier.B_attn, 0U);
    m.dst_O.assign(tier.B_attn, 1U);
    m.q_scale.assign(tier.B_attn, 0U);
    m.W_swa.assign(tier.B_attn, 1U);

    std::mt19937 rng(7777);
    std::uniform_int_distribution<int32_t> dist_w(-2500, 2500);
    std::uniform_int_distribution<int32_t> dist_b(-600, 600);
    std::uniform_int_distribution<int32_t> dist_g(3200, 5000);

    auto fill_w_block = [&](uint32_t bid) {
        for (uint32_t r = 0; r < D; ++r) {
            for (uint32_t c = 0; c < D; ++c) {
                pack_int20_to_3b(dist_w(rng), m.W_packed.data() + (static_cast<size_t>(bid) * D * D + r * D + c) * 3ULL);
            }
        }
    };

    // Drawers: 0=zero, 1=emb, 2=norm1, 3=Q, 4=K, 5=V, 6=Q_rope, 7=K_rope, 8=AttnO, 9=Oproj+res,
    // 10=gate, 11=up, 12=swiglu, 13=down+res, 126=logit0, 127=logit1
    m.active_drawer[0] = 1U;
    for (uint32_t s = 1U; s <= 13U; ++s) m.active_drawer[s] = 1U;
    m.active_drawer[126] = 1U;
    m.active_drawer[127] = 1U;

    // 1. Embed -> drawer 1, blocks [1, 2]
    fill_w_block(1U);
    fill_w_block(2U);
    m.is_real_emb[0] = 1U;
    m.dst_emb[0] = 1U;
    m.emb_base[0] = 1U;

    // 2. RMSNorm (group 0): drawer 1 -> drawer 2 (eff_dim = 16)
    m.b_grp[0] = 1U;
    m.pivot_norm[0] = 2U;
    m.count_norm[0] = 1U;
    m.eff_dim[0] = 16U;
    m.m_dim[0] = 16U;
    m.eps_scaled[0] = 2684ULL;
    m.num_scale[0] = luts.lookup_norm_scale(16U);
    m.is_real_norm[0] = 1U;
    m.src_norm[0] = 1U;
    m.dst_norm[0] = 2U;
    m.grp_id[0] = 0U;
    for (uint32_t c = 0; c < D; ++c) {
        m.valid_norm_col[c] = 1U;
        m.gamma[c] = dist_g(rng);
    }

    uint32_t lin_u = 0U, mm_i = 0U, wid_c = 10U;
    auto add_lin = [&](uint32_t src_x, uint32_t dst_d, bool use_res, uint32_t s_res) {
        fill_w_block(wid_c);
        m.is_real_lin[lin_u] = 1U;
        m.dst_lin[lin_u] = dst_d;
        m.res_en[lin_u] = use_res ? 1U : 0U;
        m.src_res[lin_u] = use_res ? s_res : 0U;
        m.fanin_lin[lin_u] = 1U;
        for (uint32_t c = 0; c < D; ++c) m.beta[static_cast<size_t>(lin_u) * D + c] = dist_b(rng);
        m.is_real_mm[mm_i] = 1U;
        m.src_X[mm_i] = src_x;
        m.acc_slot[mm_i] = lin_u;
        m.wid[mm_i] = wid_c;
        ++lin_u;
        ++mm_i;
        ++wid_c;
    };

    // Q=3, K=4, V=5 from norm1=2
    add_lin(2U, 3U, false, 0U);
    add_lin(2U, 4U, false, 0U);
    add_lin(2U, 5U, false, 0U);

    // RoPE: 3->6, 4->7
    for (uint32_t r = 0; r < 2U; ++r) {
        m.is_real_rope[r] = 1U;
        m.src_rope[r] = 3U + r;
        m.dst_rope[r] = 6U + r;
        m.rope_amp[r] = 4096U;
        for (uint32_t mi = 0; mi < D / 2U; ++mi) {
            m.Omega[static_cast<size_t>(r) * (D / 2U) + mi] = 100000000U / (mi + 1U);
        }
    }

    // Attention: Q=6, K=7, V=5 -> O=8, W_swa=3
    m.is_real_attn[0] = 1U;
    m.src_Q[0] = 6U;
    m.src_K[0] = 7U;
    m.src_V[0] = 5U;
    m.dst_O[0] = 8U;
    m.q_scale[0] = 1024U;
    m.W_swa[0] = 3U;

    // O_proj + res(1) -> 9; gate=10, up=11; swiglu=12; down+res(9)->13; logits=126,127
    add_lin(8U, 9U, true, 1U);
    add_lin(9U, 10U, false, 0U);
    add_lin(9U, 11U, false, 0U);
    m.is_real_swiglu[0] = 1U;
    m.src_gate[0] = 10U;
    m.src_up[0] = 11U;
    m.dst_swiglu[0] = 12U;
    add_lin(12U, 13U, true, 9U);
    add_lin(13U, 126U, false, 0U);
    add_lin(13U, 127U, false, 0U);

    m.validate(tok);
}

void assert_inactive_drawers_zero(const StaticModelBundle& model, const BatchWitnessBus& bus) {
    const uint32_t D = model.tier.D;
    const uint32_t T = bus.T;
    ARCHZKP_CHECK(bus.X.size() == static_cast<size_t>(model.tier.S_cap) * T * D);
    // Drawer 0 (zero anchor) and every inactive drawer must remain strictly 0 (zero idle-sink bleed)
    for (uint32_t s = 0; s < model.tier.S_cap; ++s) {
        if (s == 0U || model.active_drawer[s] == 0U) {
            const size_t base = static_cast<size_t>(s) * T * D;
            for (size_t i = 0; i < static_cast<size_t>(T) * D; ++i) {
                ARCHZKP_CHECK(bus.X[base + i] == 0);
            }
        }
    }
}

void verify_model_parity(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    const std::string& label,
    bool check_aux) {
    const auto cpu_gen = generate_greedy_cpu(model, tok, prompt, max_new_tokens);
    const auto cpu_bus = run_batch_witness_cpu(model, tok, prompt, cpu_gen.response_tokens, max_new_tokens, check_aux);
    assert_inactive_drawers_zero(model, cpu_bus);

    std::cout << "  [" << label << "] CPU gen=" << cpu_gen.response_tokens.size()
              << " tok, total_ms=" << std::fixed << std::setprecision(2) << cpu_gen.total_ms
              << " (" << cpu_gen.tokens_per_sec << " tok/s)\n";

    if (!cuda_vm_available()) {
        std::cout << "  [" << label << "] CUDA unavailable; verified CPU VM & invariants only\n";
        return;
    }

    const uint32_t needed_seq = std::max<uint32_t>(cpu_bus.T, static_cast<uint32_t>(prompt.size()) + max_new_tokens);
    CudaVmEngine engine(model, tok, std::min(model.tier.T_max, std::max<uint32_t>(needed_seq, 64U)));

    const auto cuda_gen = engine.generate_greedy(prompt, max_new_tokens, CudaLinearKernelMode::DENSE_SCALAR);
    const auto imma_gen = engine.generate_greedy(prompt, max_new_tokens, CudaLinearKernelMode::PTX_IMMA_3X3);

    ARCHZKP_CHECK(cpu_gen.response_tokens == cuda_gen.response_tokens);
    ARCHZKP_CHECK(cpu_gen.response_tokens == imma_gen.response_tokens);
    ARCHZKP_CHECK(cpu_gen.checked_logits == cuda_gen.checked_logits);
    ARCHZKP_CHECK(cpu_gen.checked_logits == imma_gen.checked_logits);

    const auto cuda_bus = engine.run_batch_witness(
        prompt, cpu_gen.response_tokens, max_new_tokens, CudaLinearKernelMode::DENSE_SCALAR, check_aux);
    const auto imma_bus = engine.run_batch_witness(
        prompt, cpu_gen.response_tokens, max_new_tokens, CudaLinearKernelMode::PTX_IMMA_3X3, check_aux);
    const auto imma_bus_repeat = engine.run_batch_witness(
        prompt, cpu_gen.response_tokens, max_new_tokens, CudaLinearKernelMode::PTX_IMMA_3X3, check_aux);

    assert_inactive_drawers_zero(model, cuda_bus);
    assert_inactive_drawers_zero(model, imma_bus);
    assert_witness_equal(cpu_bus, cuda_bus, label + "/cuda");
    assert_witness_equal(cpu_bus, imma_bus, label + "/imma");
    assert_witness_equal(imma_bus, imma_bus_repeat, label + "/imma_repeat");

    {
        ScopedEnvVar strict_g8("ARCHZKP_STRICT_G8_TIMING", "1");
        const auto imma_strict = engine.run_batch_witness(
            prompt, cpu_gen.response_tokens, max_new_tokens, CudaLinearKernelMode::PTX_IMMA_3X3, check_aux);
        assert_witness_equal(cpu_bus, imma_strict, label + "/imma_strict_g8");
    }

    std::cout << "  [BIT-EXACT PASS] " << label
              << " | CUDA Dense=" << std::fixed << std::setprecision(2) << cuda_gen.tokens_per_sec << " tok/s"
              << " | H100 IMMA=" << imma_gen.tokens_per_sec << " tok/s"
              << " (CPU == CUDA == IMMA == STRICT_G8 100% bit-identical!)\n";
}

void test_security_hardening_regressions() {
    StaticModelBundle m;
    TokenizerSpec tok;
    build_builtin_tiny_fixture(m, tok);

    // H-2: Forged tokenizer_digest rejected on validate_for_tier AND load_from_file
    {
        TokenizerSpec bad_tok = tok;
        bad_tok.tokenizer_digest[0] ^= 0xFFU;
        bool threw = false;
        try {
            bad_tok.validate_for_tier(m.tier);
        } catch (const std::exception&) {
            threw = true;
        }
        ARCHZKP_CHECK(threw);

        const auto uniq_tag = std::to_string(
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid())
#else
            0ULL
#endif
        ) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string tmp_tok =
            (std::filesystem::temp_directory_path() / ("archzkp_test_bad_tok_" + uniq_tag + ".azkp_tok")).string();
        BinaryWriter bw;
        bw.write_fixed_magic(AZKP_TOK_MAGIC);
        bw.write_u32_le(bad_tok.V_tok);
        bw.write_u32_le(bad_tok.D);
        bw.write_u32_le(bad_tok.B_tok);
        bw.write_u32_le(bad_tok.B_V);
        bw.write_u32_le(bad_tok.V_pad);
        bw.write_bytes(bad_tok.valid_vocab);
        bw.write_bytes(bad_tok.is_eos);
        bw.write_bytes(bad_tok.tokenizer_digest);
        bw.save_to_file(tmp_tok);
        bool load_threw = false;
        try {
            (void)TokenizerSpec::load_from_file(tmp_tok);
        } catch (const std::exception&) {
            load_threw = true;
        }
        std::remove(tmp_tok.c_str());
        ARCHZKP_CHECK(load_threw);
    }

    // M-2: Pre-EOF 8B file size check (must reject BEFORE allocating 24 GiB!)
    {
        const auto uniq_tag = std::to_string(
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid())
#else
            0ULL
#endif
        ) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string tmp_mdl =
            (std::filesystem::temp_directory_path() / ("archzkp_test_trunc_8b_" + uniq_tag + ".azkp_model")).string();
        BinaryWriter bw;
        bw.write_fixed_magic(AZKP_MODEL_MAGIC);
        bw.write_string(PROTOCOL_VERSION);
        bw.write_string("8B");
        bw.write_bytes(tok.tokenizer_digest);
        bw.write_u8(AZKP_ELEM_U32_LE);
        bw.write_u64_le(32768ULL);
        bw.save_to_file(tmp_mdl);
        bool trunc_threw = false;
        try {
            (void)StaticModelBundle::load_from_file(tmp_mdl);
        } catch (const std::exception&) {
            trunc_threw = true;
        }
        std::remove(tmp_mdl.c_str());
        ARCHZKP_CHECK(trunc_threw);
    }

    // M-2: Empty dst_emb in validate() & out-of-range dst_emb in CompiledSchedule::build() (no SEGV)
    {
        StaticModelBundle bad_m = m;
        bad_m.dst_emb.clear();
        bool threw = false;
        try {
            bad_m.validate(tok);
        } catch (const std::exception&) {
            threw = true;
        }
        ARCHZKP_CHECK(threw);

        StaticModelBundle bad_sched = m;
        bad_sched.dst_emb[0] = 999999U;
        bool sched_threw = false;
        try {
            (void)CompiledSchedule::build(bad_sched);
        } catch (const std::exception&) {
            sched_threw = true;
        }
        ARCHZKP_CHECK(sched_threw);
    }

    // M-3: CudaVmEngine::generate_greedy rejects prompt_len + max_new_tokens > max_seq_len upfront
    if (cuda_vm_available()) {
        CudaVmEngine eng(m, tok, 16U);
        bool threw = false;
        try {
            (void)eng.generate_greedy({2U, 3U, 4U, 5U}, 100U, CudaLinearKernelMode::PTX_IMMA_3X3);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ARCHZKP_CHECK(threw);
    }

    std::cout << "[PASS] Security hardening regressions (H-2 forged digest, M-2 OOM/size/bounds, M-3 seq cap)\n";
}

// Round-1 Fix 1: Oblivious full-causal (0..t) attention scan parity across W_swa = 1, 2, T (at T = 16 >= 8)
void test_swa_oblivious_full_causal_parity() {
    StaticModelBundle base_m;
    TokenizerSpec tok;
    build_builtin_tiny_fixture(base_m, tok);

    // Suppress premature EOS (token 1 lives in logit0 drawer 126, column 1 -> lin slot 6, col 1)
    // so multi-step autoregressive decode runs all 6 steps (prompt=10 + resp=6 -> L_seq=15 -> T=16 >= 8).
    for (uint32_t u = 0; u < base_m.tier.N_lin; ++u) {
        if (base_m.is_real_lin[u] == 1U && base_m.dst_lin[u] == 126U) {
            base_m.beta[static_cast<size_t>(u) * base_m.tier.D + 1U] = -500000;
        }
    }
    base_m.validate(tok);

    const std::vector<uint32_t> prompt = {2U, 5U, 9U, 3U, 7U, 11U, 14U, 6U, 4U, 8U};
    const uint32_t max_new_tokens = 6U;
    const uint32_t expected_T = 16U;

    std::vector<std::vector<int32_t>> o_attn_by_w;
    const uint32_t w_cases[3] = {1U, 2U, expected_T};
    for (uint32_t w_val : w_cases) {
        StaticModelBundle m = base_m;
        m.W_swa[0] = w_val;
        m.validate(tok);

        const auto cpu_gen = generate_greedy_cpu(m, tok, prompt, max_new_tokens);
        ARCHZKP_CHECK(cpu_gen.response_tokens.size() == max_new_tokens);
        const auto cpu_bus = run_batch_witness_cpu(m, tok, prompt, cpu_gen.response_tokens, max_new_tokens, true);
        ARCHZKP_CHECK(cpu_bus.T == expected_T && cpu_bus.T >= 8U);
        o_attn_by_w.push_back(cpu_bus.O_attn);

        if (cuda_vm_available()) {
            CudaVmEngine engine(m, tok, 32U);
            for (auto mode : {CudaLinearKernelMode::DENSE_SCALAR, CudaLinearKernelMode::PTX_IMMA_3X3}) {
                const auto gpu_gen = engine.generate_greedy(prompt, max_new_tokens, mode);
                ARCHZKP_CHECK(cpu_gen.response_tokens == gpu_gen.response_tokens);
                ARCHZKP_CHECK(cpu_gen.checked_logits == gpu_gen.checked_logits);

                const auto gpu_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, max_new_tokens, mode, true);
                assert_witness_equal(cpu_bus, gpu_bus, "swa_w" + std::to_string(w_val));
            }
        }
    }
    // Confirm distinct sliding-window masks genuinely change attention outputs across W_swa = 1, 2, T
    ARCHZKP_CHECK(o_attn_by_w[0] != o_attn_by_w[1]);
    ARCHZKP_CHECK(o_attn_by_w[1] != o_attn_by_w[2]);
    std::cout << "[PASS] Oblivious full-causal attention scan parity across W_swa = {1, 2, T=16}\n";
}

// Round-1 Fix 2: Multi-batch head-tiled Pool 4 Attention witness extraction (SMALL tier at T=512: B_attn=64 > h_batch=14 -> 5 tiles)
void test_head_tiled_pool4_witness_parity() {
    const auto tier = TierConfig::get("SMALL");
    const uint32_t D = tier.D;  // 16
    const auto& luts = PublicLuts::instance();

    TokenizerSpec tok;
    tok.V_tok = 32U;
    tok.D = D;
    tok.B_tok = 2U;
    tok.B_V = 2U;
    tok.V_pad = 32U;
    tok.valid_vocab.assign(32U, 1U);
    tok.valid_vocab[29] = 0U;
    tok.is_eos.assign(32U, 0U);
    tok.is_eos[1] = 1U;
    tok.tokenizer_digest = tok.compute_digest();

    StaticModelBundle m;
    m.protocol_version = PROTOCOL_VERSION;
    m.tier = tier;
    m.tokenizer_digest = tok.tokenizer_digest;
    m.active_drawer.assign(tier.S_cap, 0U);
    m.W_packed.assign(static_cast<size_t>(tier.R_cap) * D * D * 3ULL, 0U);
    m.is_real_emb.assign(tier.B_emb_max, 0U);
    m.dst_emb.assign(tier.B_emb_max, 1U);
    m.emb_base.assign(tier.B_emb_max, 0U);
    m.is_real_mm.assign(tier.I_mm, 0U);
    m.src_X.assign(tier.I_mm, 0U);
    m.acc_slot.assign(tier.I_mm, 0U);
    m.wid.assign(tier.I_mm, 0U);
    m.is_real_lin.assign(tier.N_lin, 0U);
    m.dst_lin.assign(tier.N_lin, 1U);
    m.res_en.assign(tier.N_lin, 0U);
    m.src_res.assign(tier.N_lin, 0U);
    m.fanin_lin.assign(tier.N_lin, 0U);
    m.beta.assign(static_cast<size_t>(tier.N_lin) * D, 0);
    m.is_real_norm.assign(tier.B_norm, 0U);
    m.src_norm.assign(tier.B_norm, 0U);
    m.dst_norm.assign(tier.B_norm, 1U);
    m.grp_id.assign(tier.B_norm, tier.G_norm - 1U);
    m.valid_norm_col.assign(static_cast<size_t>(tier.B_norm) * D, 0U);
    m.gamma.assign(static_cast<size_t>(tier.B_norm) * D, 0);
    m.b_grp.assign(tier.G_norm, 0U);
    m.pivot_norm.assign(tier.G_norm, 1U);
    m.count_norm.assign(tier.G_norm, 0U);
    m.eff_dim.assign(tier.G_norm, 1U);
    m.m_dim.assign(tier.G_norm, 0U);
    m.eps_scaled.assign(tier.G_norm, 1ULL);
    m.num_scale.assign(tier.G_norm, luts.lookup_norm_scale(1U));
    m.is_real_rope.assign(tier.B_rope, 0U);
    m.src_rope.assign(tier.B_rope, 0U);
    m.dst_rope.assign(tier.B_rope, 1U);
    m.rope_amp.assign(tier.B_rope, 0U);
    m.Omega.assign(static_cast<size_t>(tier.B_rope) * (D / 2U), 0U);
    m.is_real_swiglu.assign(tier.B_swiglu, 0U);
    m.src_gate.assign(tier.B_swiglu, 0U);
    m.src_up.assign(tier.B_swiglu, 0U);
    m.dst_swiglu.assign(tier.B_swiglu, 1U);
    m.is_real_attn.assign(tier.B_attn, 0U);
    m.src_Q.assign(tier.B_attn, 0U);
    m.src_K.assign(tier.B_attn, 0U);
    m.src_V.assign(tier.B_attn, 0U);
    m.dst_O.assign(tier.B_attn, 1U);
    m.q_scale.assign(tier.B_attn, 0U);
    m.W_swa.assign(tier.B_attn, 1U);

    std::mt19937 rng(20261214);
    std::uniform_int_distribution<int32_t> dist_w(-1800, 1800);
    std::uniform_int_distribution<int32_t> dist_b(-400, 400);
    std::uniform_int_distribution<int32_t> dist_g(3200, 4800);
    auto fill_w_block = [&](uint32_t bid) {
        for (uint32_t r = 0; r < D; ++r) {
            for (uint32_t c = 0; c < D; ++c) {
                pack_int20_to_3b(dist_w(rng), m.W_packed.data() + (static_cast<size_t>(bid) * D * D + r * D + c) * 3ULL);
            }
        }
    };

    m.active_drawer[0] = 1U;
    for (uint32_t s = 1U; s <= 17U; ++s) m.active_drawer[s] = 1U;
    m.active_drawer[tier.S_cap - 2U] = 1U;
    m.active_drawer[tier.S_cap - 1U] = 1U;

    fill_w_block(1U);
    fill_w_block(2U);
    m.is_real_emb[0] = 1U;
    m.dst_emb[0] = 1U;
    m.emb_base[0] = 1U;

    m.b_grp[0] = 1U;
    m.pivot_norm[0] = 2U;
    m.count_norm[0] = 1U;
    m.eff_dim[0] = 16U;
    m.m_dim[0] = 16U;
    m.eps_scaled[0] = 2684ULL;
    m.num_scale[0] = luts.lookup_norm_scale(16U);
    m.is_real_norm[0] = 1U;
    m.src_norm[0] = 1U;
    m.dst_norm[0] = 2U;
    m.grp_id[0] = 0U;
    for (uint32_t c = 0; c < D; ++c) {
        m.valid_norm_col[c] = 1U;
        m.gamma[c] = dist_g(rng);
    }

    uint32_t lin_u = 0U, mm_i = 0U, wid_c = 10U;
    auto add_lin_multi = [&](const std::vector<uint32_t>& srcs, uint32_t dst_d, bool use_res, uint32_t s_res) {
        m.is_real_lin[lin_u] = 1U;
        m.dst_lin[lin_u] = dst_d;
        m.res_en[lin_u] = use_res ? 1U : 0U;
        m.src_res[lin_u] = use_res ? s_res : 0U;
        m.fanin_lin[lin_u] = static_cast<uint32_t>(srcs.size());
        for (uint32_t c = 0; c < D; ++c) m.beta[static_cast<size_t>(lin_u) * D + c] = dist_b(rng);
        for (uint32_t sx : srcs) {
            fill_w_block(wid_c);
            m.is_real_mm[mm_i] = 1U;
            m.src_X[mm_i] = sx;
            m.acc_slot[mm_i] = lin_u;
            m.wid[mm_i] = wid_c;
            ++mm_i;
            ++wid_c;
        }
        ++lin_u;
    };

    // Q=3, K=4, V=5 from norm=2; RoPE 3->6, 4->7
    add_lin_multi({2U}, 3U, false, 0U);
    add_lin_multi({2U}, 4U, false, 0U);
    add_lin_multi({2U}, 5U, false, 0U);
    for (uint32_t r = 0; r < 2U; ++r) {
        m.is_real_rope[r] = 1U;
        m.src_rope[r] = 3U + r;
        m.dst_rope[r] = 6U + r;
        m.rope_amp[r] = 4096U;
        for (uint32_t mi = 0; mi < D / 2U; ++mi) {
            m.Omega[static_cast<size_t>(r) * (D / 2U) + mi] = 100000000U / (mi + 1U);
        }
    }

    // Place 5 active heads across all 5 head batches [0,14), [14,28), [28,42), [42,56), [56,64)
    const uint32_t active_heads[5] = {0U, 14U, 29U, 43U, 63U};
    const uint32_t head_w_swa[5]   = {1U, 2U, 7U, 64U, 512U};
    for (uint32_t idx = 0; idx < 5U; ++idx) {
        const uint32_t h = active_heads[idx];
        m.is_real_attn[h] = 1U;
        m.src_Q[h] = 6U;
        m.src_K[h] = 7U;
        m.src_V[h] = 5U;
        m.dst_O[h] = 8U + idx;
        m.q_scale[h] = 1024U;
        m.W_swa[h] = head_w_swa[idx];
    }

    // O_proj (fanin=5) -> 13; gate=14, up=15; swiglu=16; down->17; logits=510,511
    add_lin_multi({8U, 9U, 10U, 11U, 12U}, 13U, true, 1U);
    add_lin_multi({13U}, 14U, false, 0U);
    add_lin_multi({13U}, 15U, false, 0U);
    m.is_real_swiglu[5] = 1U;
    m.src_gate[5] = 14U;
    m.src_up[5] = 15U;
    m.dst_swiglu[5] = 16U;
    add_lin_multi({16U}, 17U, true, 13U);
    const uint32_t logit0_slot = lin_u;
    add_lin_multi({17U}, tier.S_cap - 2U, false, 0U);
    add_lin_multi({17U}, tier.S_cap - 1U, false, 0U);
    m.beta[static_cast<size_t>(logit0_slot) * D + 1U] = -500000;  // avoid early EOS

    m.validate(tok);

    // Prompt length 257 + 2 new tokens -> L_seq = 258 -> T = 512 (h_batch = 14 < B_attn = 64 -> 5 batches!)
    std::vector<uint32_t> prompt(257U);
    for (uint32_t i = 0; i < 257U; ++i) {
        prompt[i] = 2U + (i % 26U);  // valid non-EOS tokens in [2, 27]
    }
    const uint32_t max_new_tokens = 2U;

    const auto cpu_gen = generate_greedy_cpu(m, tok, prompt, max_new_tokens);
    const auto cpu_bus = run_batch_witness_cpu(m, tok, prompt, cpu_gen.response_tokens, max_new_tokens, true);
    ARCHZKP_CHECK(cpu_bus.T == 512U);
    const size_t bytes_per_head =
        static_cast<size_t>(cpu_bus.T) * cpu_bus.T * 68ULL +
        static_cast<size_t>(cpu_bus.T) * D * 36ULL +
        static_cast<size_t>(cpu_bus.T) * 20ULL;
    const size_t h_batch = std::clamp<size_t>(
        (256ULL << 20) / std::max<size_t>(bytes_per_head, 1ULL), 1ULL, static_cast<size_t>(tier.B_attn));
    ARCHZKP_CHECK(tier.B_attn > h_batch);  // 64 > 14 (5 head tiles including tail batch of 8)

    if (!cuda_vm_available()) {
        std::cout << "[PASS] SMALL T=512 multi-head SWA fixture validated on CPU (CUDA unavailable; B_attn="
                  << tier.B_attn << " > h_batch=" << h_batch << ")\n";
        return;
    }

    CudaVmEngine engine(m, tok, 512U);
    for (auto mode : {CudaLinearKernelMode::DENSE_SCALAR, CudaLinearKernelMode::PTX_IMMA_3X3}) {
        const auto gpu_gen = engine.generate_greedy(prompt, max_new_tokens, mode);
        ARCHZKP_CHECK(cpu_gen.response_tokens == gpu_gen.response_tokens);
        ARCHZKP_CHECK(cpu_gen.checked_logits == gpu_gen.checked_logits);
        const auto gpu_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, max_new_tokens, mode, true);
        assert_witness_equal(cpu_bus, gpu_bus, "SMALL_T512_head_tiled");
    }
    std::cout << "[PASS] Head-tiled Pool 4 witness parity (SMALL T=512, B_attn=" << tier.B_attn
              << " > h_batch=" << h_batch << ", 5 batches, all witness fields bit-identical)\n";
}

// Verify single CudaVmEngine reuse across heterogeneous T <= max_seq_len and live toggle of
// ARCHZKP_STRICT_G8_TIMING (0 vs 1) for both full and minimal_online_bus=true witness buses.
void test_heterogeneous_t_and_idle_skip_parity() {
    if (!cuda_vm_available()) {
        std::cout << "[SKIP] test_heterogeneous_t_and_idle_skip_parity (no CUDA GPU available)\n";
        return;
    }
    StaticModelBundle m;
    TokenizerSpec tok;
    build_builtin_tiny_fixture(m, tok);
    for (uint32_t u = 0; u < m.tier.N_lin; ++u) {
        if (m.is_real_lin[u] == 1U && m.dst_lin[u] == 126U) {
            m.beta[static_cast<size_t>(u) * m.tier.D + 1U] = -500000;
        }
    }
    m.validate(tok);

    // Construct ONE engine at max_T = 64 and run heterogeneous T = 16, 8, 32, 4, 64 back-to-back!
    CudaVmEngine engine(m, tok, 64U);
    const std::vector<std::pair<uint32_t, uint32_t>> cases = {
        {10U, 4U},   // L_seq = 13 -> T = 16
        {4U,  3U},   // L_seq = 6  -> T = 8
        {20U, 6U},   // L_seq = 25 -> T = 32
        {2U,  2U},   // L_seq = 3  -> T = 4
        {40U, 8U},   // L_seq = 47 -> T = 64
    };
    for (const auto& [p_len, mnt] : cases) {
        std::vector<uint32_t> prompt(p_len);
        for (uint32_t i = 0; i < p_len; ++i) {
            prompt[i] = 2U + ((i * 7U + p_len) % 26U);
        }
        const auto cpu_gen = generate_greedy_cpu(m, tok, prompt, mnt);
        const auto cpu_bus = run_batch_witness_cpu(m, tok, prompt, cpu_gen.response_tokens, mnt, true);

        for (auto mode : {CudaLinearKernelMode::PTX_IMMA_3X3, CudaLinearKernelMode::DENSE_SCALAR}) {
            BatchWitnessBus fast_bus;
            BatchWitnessBus fast_min_bus;
            {
                ScopedEnvVar fast_env("ARCHZKP_STRICT_G8_TIMING", "0");
                fast_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, mnt, mode, true, false);
                fast_min_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, mnt, mode, true, true);
            }
            BatchWitnessBus strict_bus;
            BatchWitnessBus strict_min_bus;
            {
                ScopedEnvVar strict_env("ARCHZKP_STRICT_G8_TIMING", "1");
                strict_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, mnt, mode, true, false);
                strict_min_bus = engine.run_batch_witness(prompt, cpu_gen.response_tokens, mnt, mode, true, true);
            }
            assert_inactive_drawers_zero(m, fast_bus);
            assert_inactive_drawers_zero(m, strict_bus);
            assert_witness_equal(cpu_bus, fast_bus, "het_t_fast");
            assert_witness_equal(cpu_bus, strict_bus, "het_t_strict");
            assert_witness_equal(fast_min_bus, strict_min_bus, "het_t_minimal_bus");
        }
    }
    std::cout << "[PASS] Heterogeneous T={16,8,32,4,64} reuse on single CudaVmEngine & idle-skip == strict-G8 == CPU parity\n";
}

// H-1 (G8): Constant-work timing test on 1.5B container (40 vs 102,400 active micro-ops at T=64)
void test_g8_constant_work_1b() {
    if (!cuda_vm_available()) {
        std::cout << "[SKIP] test_g8_constant_work_1b (no CUDA GPU available)\n";
        return;
    }
    ScopedEnvVar g8_env("ARCHZKP_STRICT_G8_TIMING", "1");
    const auto tier = TierConfig::get("1.5B");
    const uint32_t D = tier.D;  // 128
    const auto& luts = PublicLuts::instance();

    TokenizerSpec tok;
    tok.V_tok = 256U;
    tok.D = D;
    tok.B_tok = 2U;
    tok.B_V = 2U;
    tok.V_pad = 256U;
    tok.valid_vocab.assign(256U, 1U);
    tok.is_eos.assign(256U, 0U);
    tok.is_eos[1] = 1U;
    tok.tokenizer_digest = tok.compute_digest();

    auto make_1b_model = [&](uint32_t target_mm) -> StaticModelBundle {
        StaticModelBundle m;
        m.protocol_version = PROTOCOL_VERSION;
        m.tier = tier;
        m.tokenizer_digest = tok.tokenizer_digest;
        m.active_drawer.assign(tier.S_cap, 0U);
        m.W_packed.assign(static_cast<size_t>(tier.R_cap) * D * D * 3ULL, 0U);
        m.is_real_emb.assign(tier.B_emb_max, 0U);
        m.dst_emb.assign(tier.B_emb_max, 1U);
        m.emb_base.assign(tier.B_emb_max, 0U);
        m.is_real_mm.assign(tier.I_mm, 0U);
        m.src_X.assign(tier.I_mm, 0U);
        m.acc_slot.assign(tier.I_mm, 0U);
        m.wid.assign(tier.I_mm, 0U);
        m.is_real_lin.assign(tier.N_lin, 0U);
        m.dst_lin.assign(tier.N_lin, 1U);
        m.res_en.assign(tier.N_lin, 0U);
        m.src_res.assign(tier.N_lin, 0U);
        m.fanin_lin.assign(tier.N_lin, 0U);
        m.beta.assign(static_cast<size_t>(tier.N_lin) * D, 0);
        m.is_real_norm.assign(tier.B_norm, 0U);
        m.src_norm.assign(tier.B_norm, 0U);
        m.dst_norm.assign(tier.B_norm, 1U);
        m.grp_id.assign(tier.B_norm, 0U);
        m.valid_norm_col.assign(static_cast<size_t>(tier.B_norm) * D, 0U);
        m.gamma.assign(static_cast<size_t>(tier.B_norm) * D, 0);
        m.b_grp.assign(tier.G_norm, 0U);
        m.pivot_norm.assign(tier.G_norm, 1U);
        m.count_norm.assign(tier.G_norm, 0U);
        m.eff_dim.assign(tier.G_norm, 1U);
        m.m_dim.assign(tier.G_norm, 0U);
        m.eps_scaled.assign(tier.G_norm, 1ULL);
        m.num_scale.assign(tier.G_norm, luts.lookup_norm_scale(1U));
        m.is_real_rope.assign(tier.B_rope, 0U);
        m.src_rope.assign(tier.B_rope, 0U);
        m.dst_rope.assign(tier.B_rope, 1U);
        m.rope_amp.assign(tier.B_rope, 0U);
        m.Omega.assign(static_cast<size_t>(tier.B_rope) * (D / 2U), 0U);
        m.is_real_swiglu.assign(tier.B_swiglu, 0U);
        m.src_gate.assign(tier.B_swiglu, 0U);
        m.src_up.assign(tier.B_swiglu, 0U);
        m.dst_swiglu.assign(tier.B_swiglu, 1U);
        m.is_real_attn.assign(tier.B_attn, 0U);
        m.src_Q.assign(tier.B_attn, 0U);
        m.src_K.assign(tier.B_attn, 0U);
        m.src_V.assign(tier.B_attn, 0U);
        m.dst_O.assign(tier.B_attn, 1U);
        m.q_scale.assign(tier.B_attn, 0U);
        m.W_swa.assign(tier.B_attn, 1U);

        // 16 embed drawers (1..16) -> fanin=16 per linear slot
        m.active_drawer[0] = 1U;
        for (uint32_t e = 0; e < 16U; ++e) {
            m.active_drawer[1U + e] = 1U;
            m.is_real_emb[e] = 1U;
            m.dst_emb[e] = 1U + e;
            m.emb_base[e] = 1U + e * tok.B_tok;
        }
        const uint32_t fanin = 16U;
        const uint32_t n_extra_slots = (target_mm > 32U) ? ((target_mm - 32U) / fanin) : 0U;
        uint32_t mm_cur = 0U;
        uint32_t wid_cur = 64U;
        auto add_slot = [&](uint32_t u, uint32_t dst_d, uint32_t f) {
            m.active_drawer[dst_d] = 1U;
            m.is_real_lin[u] = 1U;
            m.dst_lin[u] = dst_d;
            m.fanin_lin[u] = f;
            for (uint32_t k = 0; k < f; ++k) {
                m.is_real_mm[mm_cur] = 1U;
                m.src_X[mm_cur] = 1U + (k % 16U);
                m.acc_slot[mm_cur] = u;
                m.wid[mm_cur] = wid_cur++;
                ++mm_cur;
            }
        };
        for (uint32_t u = 0; u < n_extra_slots; ++u) {
            add_slot(u, 17U + u, fanin);
        }
        // Two logit drawers at S_cap - 2, S_cap - 1
        add_slot(n_extra_slots, tier.S_cap - 2U, fanin);
        add_slot(n_extra_slots + 1U, tier.S_cap - 1U, fanin);
        m.validate_metadata(tok);
        return m;
    };

    const std::vector<uint32_t> prompt(63, 2U);
    auto measure = [&](uint32_t target_mm, CudaLinearKernelMode mode, bool aux) -> double {
        StaticModelBundle m = make_1b_model(target_mm);
        CudaVmEngine eng(m, tok, 64U);
        const auto gen = eng.generate_greedy(prompt, 1U, mode);
        // Warmup 1 run
        (void)eng.run_batch_witness(prompt, gen.response_tokens, 1U, mode, aux);
        std::vector<double> samples;
        samples.reserve(3);
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)eng.run_batch_witness(prompt, gen.response_tokens, 1U, mode, aux);
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        return samples[1];
    };

    for (auto mode : {CudaLinearKernelMode::PTX_IMMA_3X3, CudaLinearKernelMode::DENSE_SCALAR}) {
        const char* mname = (mode == CudaLinearKernelMode::PTX_IMMA_3X3) ? "IMMA" : "SCALAR";
        for (bool aux : {false, true}) {
            const double t_sparse = measure(40U, mode, aux);
            const double t_dense  = measure(102400U, mode, aux);
            const double ratio = (t_sparse > t_dense) ? (t_sparse / t_dense) : (t_dense / t_sparse);
            std::cout << "  [G8 1B T=64 " << mname << " aux=" << (aux ? "true" : "false") << "] "
                      << "40_mm=" << std::fixed << std::setprecision(2) << t_sparse << " ms vs "
                      << "102400_mm=" << t_dense << " ms (ratio=" << ratio << "x)\n";
            ARCHZKP_CHECK(ratio < 1.15);
        }
    }
    std::cout << "[PASS] H-1 (G8) constant-work 1B batch witness timing audit\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        test_isqrt_and_pack();
        test_imma_gemm_3x3();
        test_security_hardening_regressions();
        test_swa_oblivious_full_causal_parity();
        test_head_tiled_pool4_witness_parity();
        test_heterogeneous_t_and_idle_skip_parity();

        // Always run built-in self-contained TINY fixture
        {
            StaticModelBundle m;
            TokenizerSpec tok;
            build_builtin_tiny_fixture(m, tok);
            verify_model_parity(m, tok, {2U, 5U, 9U, 3U}, 6U, "builtin_TINY", true);
        }

        // Optional external model parity test & G8 1B timing test via CLI flags:
        // test_m1_vm_imma --model <m> --tok <t> [--prompt-ids 1,2,3] [--max-new-tokens 8] [--skip-aux] [--g8-test-1b]
        std::string model_path, tok_path, prompt_csv;
        uint32_t max_new = 4U;
        bool check_aux = true;
        bool run_g8_1b = false;
        for (int i = 1; i < argc; ++i) {
            std::string a(argv[i]);
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--tok" && i + 1 < argc) tok_path = argv[++i];
            else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
            else if (a == "--max-new-tokens" && i + 1 < argc) max_new = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--skip-aux") check_aux = false;
            else if (a == "--g8-test-1b") run_g8_1b = true;
        }
        if (run_g8_1b) {
            test_g8_constant_work_1b();
        }
        if (!model_path.empty() && !tok_path.empty()) {
            const auto tok = TokenizerSpec::load_from_file(tok_path);
            const auto model = StaticModelBundle::load_from_file(model_path);
            model.validate(tok);
            std::vector<uint32_t> prompt;
            if (!prompt_csv.empty()) {
                size_t pos = 0;
                while (pos < prompt_csv.size()) {
                    size_t comma = prompt_csv.find(',', pos);
                    if (comma == std::string::npos) comma = prompt_csv.size();
                    prompt.push_back(static_cast<uint32_t>(std::stoul(prompt_csv.substr(pos, comma - pos))));
                    pos = comma + 1;
                }
            } else {
                prompt = {2U, 3U, 4U, 5U};
            }
            verify_model_parity(model, tok, prompt, max_new, model.tier.tier_id + "_external", check_aux);
        }

        std::cout << "[ALL PASS] test_m1_vm_imma\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_m1_vm_imma: " << ex.what() << "\n";
        return 1;
    }
}
