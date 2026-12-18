#include "archzkp/protocol/protocol.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace archzkp;
namespace fs = std::filesystem;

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

Seed256 make_det_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 79U + i * 37U + 19U) & 0xFFU);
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

template <typename Ex, typename Fn>
bool expect_throws_type(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const Ex&) {
        return true;
    }
}

void pack_int20(int32_t w, uint8_t* dst) {
    ARCHZKP_CHECK(w >= INT20_MIN && w <= INT20_MAX);
    const uint32_t u = static_cast<uint32_t>(w);
    dst[0] = static_cast<uint8_t>(u & 0xFFU);
    dst[1] = static_cast<uint8_t>((u >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((u >> 16U) & 0xFFU);
}

void set_w_tile(StaticModelBundle& m, uint32_t block_id, std::mt19937_64& rng, int32_t amp = 512) {
    const uint32_t D = m.tier.D;
    const size_t base = static_cast<size_t>(block_id) * D * D * 3ULL;
    std::uniform_int_distribution<int32_t> dist(-amp, amp);
    for (uint32_t i = 0; i < D * D; ++i) {
        pack_int20(dist(rng), m.W_packed.data() + base + static_cast<size_t>(i) * 3ULL);
    }
}

TokenizerSpec make_tokenizer(uint32_t v_tok, uint32_t D, uint32_t eos_id = 1U) {
    const auto dims = TokenizerDims::from_v_tok(v_tok, D);
    TokenizerSpec tok;
    tok.V_tok = dims.V_tok;
    tok.D = dims.D;
    tok.B_tok = dims.B_tok;
    tok.B_V = dims.B_V;
    tok.V_pad = dims.V_pad;
    tok.valid_vocab.assign(tok.V_pad, 0U);
    tok.is_eos.assign(tok.V_pad, 0U);
    for (uint32_t i = 0; i < tok.V_tok; ++i) tok.valid_vocab[i] = 1U;
    tok.is_eos[eos_id] = 1U;
    tok.tokenizer_digest = compute_tokenizer_digest(tok);
    return tok;
}

// Build genuinely heterogeneous Transformer models inside the same Tier container:
//   arch_kind == 0: Mini-Llama (1 layer, no bias, global attention)
//   arch_kind == 1: Mini-Qwen2 (1 layer, QKV+MLP biases, SWA W_swa = 2, wider FFN)
//   arch_kind == 2: Mini-Qwen3 (2 layers, QK-Norm RMSNorm groups, different drawer/slot occupancy)
StaticModelBundle build_heterogeneous_model(const std::string& tier_id,
                                            const TokenizerSpec& tok,
                                            int arch_kind,
                                            uint64_t seed,
                                            bool force_deterministic_non_eos = false) {
    const auto tier = TierConfig::get(tier_id);
    const uint32_t D = tier.D;
    const auto& luts = PublicLuts::instance();
    std::mt19937_64 rng(seed);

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

    uint32_t next_drawer = 1U;
    uint32_t next_w = 1U;
    uint32_t next_emb = 0U;
    uint32_t next_mm = 0U;
    uint32_t next_lin = 0U;
    uint32_t next_norm = 0U;
    uint32_t next_grp = 1U;
    uint32_t next_rope = 0U;
    uint32_t next_swi = 0U;
    uint32_t next_attn = 0U;

    m.active_drawer[0] = 1U;

    auto alloc_drawer = [&]() -> uint32_t {
        const uint32_t d = next_drawer++;
        ARCHZKP_CHECK(d < tier.S_cap - tok.B_V);
        m.active_drawer[d] = 1U;
        return d;
    };

    auto add_emb = [&](uint32_t count) -> std::vector<uint32_t> {
        std::vector<uint32_t> ds;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t u = next_emb++;
            const uint32_t d = alloc_drawer();
            const uint32_t base_w = next_w;
            next_w += tok.B_tok;
            ARCHZKP_CHECK(next_w <= tier.R_cap);
            for (uint32_t b = 0; b < tok.B_tok; ++b) set_w_tile(m, base_w + b, rng, 1024);
            m.is_real_emb[u] = 1U;
            m.dst_emb[u] = d;
            m.emb_base[u] = base_w;
            ds.push_back(d);
        }
        return ds;
    };

    auto add_rmsnorm = [&](const std::vector<uint32_t>& srcs) -> std::vector<uint32_t> {
        const uint32_t g = next_grp++;
        std::vector<uint32_t> dsts;
        for (size_t k = 0; k < srcs.size(); ++k) dsts.push_back(alloc_drawer());
        m.b_grp[g] = 1U;
        m.pivot_norm[g] = dsts.front();
        m.count_norm[g] = static_cast<uint32_t>(srcs.size());
        m.eff_dim[g] = static_cast<uint32_t>(srcs.size()) * D;
        m.m_dim[g] = m.eff_dim[g];
        m.eps_scaled[g] = 168ULL;
        m.num_scale[g] = luts.lookup_norm_scale(m.eff_dim[g]);
        for (size_t k = 0; k < srcs.size(); ++k) {
            const uint32_t u = next_norm++;
            m.is_real_norm[u] = 1U;
            m.src_norm[u] = srcs[k];
            m.dst_norm[u] = dsts[k];
            m.grp_id[u] = g;
            for (uint32_t c = 0; c < D; ++c) {
                m.valid_norm_col[static_cast<size_t>(u) * D + c] = 1U;
                m.gamma[static_cast<size_t>(u) * D + c] = 4096 + static_cast<int32_t>((rng() % 513) - 256);
            }
        }
        return dsts;
    };

    auto add_linear = [&](const std::vector<uint32_t>& srcs,
                          uint32_t out_tiles,
                          bool with_bias,
                          const std::vector<uint32_t>& res_srcs,
                          const std::vector<uint32_t>& dst_override,
                          int32_t w_amp = 512) -> std::vector<uint32_t> {
        std::vector<uint32_t> dsts;
        for (uint32_t o = 0; o < out_tiles; ++o) {
            const uint32_t u = next_lin++;
            const uint32_t d = dst_override.empty() ? alloc_drawer() : dst_override[o];
            m.active_drawer[d] = 1U;
            m.is_real_lin[u] = 1U;
            m.dst_lin[u] = d;
            m.fanin_lin[u] = static_cast<uint32_t>(srcs.size());
            if (!res_srcs.empty()) {
                m.res_en[u] = 1U;
                m.src_res[u] = res_srcs[o];
            }
            if (with_bias) {
                for (uint32_t c = 0; c < D; ++c) {
                    m.beta[static_cast<size_t>(u) * D + c] = static_cast<int32_t>((rng() % 2049) - 1024);
                }
            }
            for (uint32_t s : srcs) {
                const uint32_t i = next_mm++;
                const uint32_t w = next_w++;
                ARCHZKP_CHECK(w < tier.R_cap);
                if (w_amp > 0) set_w_tile(m, w, rng, w_amp);
                m.is_real_mm[i] = 1U;
                m.src_X[i] = s;
                m.acc_slot[i] = u;
                m.wid[i] = w;
            }
            dsts.push_back(d);
        }
        return dsts;
    };

    auto add_rope = [&](uint32_t src) -> uint32_t {
        const uint32_t u = next_rope++;
        const uint32_t d = alloc_drawer();
        m.is_real_rope[u] = 1U;
        m.src_rope[u] = src;
        m.dst_rope[u] = d;
        m.rope_amp[u] = 4096U;
        for (uint32_t k = 0; k < D / 2U; ++k) {
            m.Omega[static_cast<size_t>(u) * (D / 2U) + k] = 10000U + k * 7777U;
        }
        return d;
    };

    const uint32_t n_hidden = 2U;
    const uint32_t n_layers = (arch_kind == 2) ? 2U : 1U;
    const bool use_bias = (arch_kind == 1);
    const bool use_qk_norm = (arch_kind == 2);
    const uint32_t swa_win = (arch_kind == 1) ? 2U : tier.T_max;

    auto cur = add_emb(n_hidden);
    for (uint32_t layer = 0; layer < n_layers; ++layer) {
        auto normed = add_rmsnorm(cur);
        auto q_raw = add_linear(normed, 2U, use_bias, {}, {});
        auto k_raw = add_linear(normed, 1U, use_bias, {}, {});
        auto v_raw = add_linear(normed, 1U, use_bias, {}, {});

        std::vector<uint32_t> q_in = q_raw;
        std::vector<uint32_t> k_in = k_raw;
        if (use_qk_norm) {
            q_in = {add_rmsnorm({q_raw[0]})[0], add_rmsnorm({q_raw[1]})[0]};
            k_in = {add_rmsnorm({k_raw[0]})[0]};
        }
        const uint32_t q0 = add_rope(q_in[0]);
        const uint32_t q1 = add_rope(q_in[1]);
        const uint32_t k0 = add_rope(k_in[0]);

        std::vector<uint32_t> attn_out;
        for (uint32_t qh : {q0, q1}) {
            const uint32_t h = next_attn++;
            const uint32_t dst = alloc_drawer();
            m.is_real_attn[h] = 1U;
            m.src_Q[h] = qh;
            m.src_K[h] = k0;
            m.src_V[h] = v_raw[0];
            m.dst_O[h] = dst;
            m.q_scale[h] = 1024U;
            m.W_swa[h] = swa_win;
            attn_out.push_back(dst);
        }

        cur = add_linear(attn_out, n_hidden, use_bias, cur, {});
        auto mlp_in = add_rmsnorm(cur);
        const uint32_t n_ff = (arch_kind == 1) ? 3U : 2U;
        auto gate = add_linear(mlp_in, n_ff, use_bias, {}, {}, 2048);
        auto up = add_linear(mlp_in, n_ff, use_bias, {}, {}, 1024);
        std::vector<uint32_t> swi_out;
        for (uint32_t f = 0; f < n_ff; ++f) {
            const uint32_t u = next_swi++;
            const uint32_t dst = alloc_drawer();
            m.is_real_swiglu[u] = 1U;
            m.src_gate[u] = gate[f];
            m.src_up[u] = up[f];
            m.dst_swiglu[u] = dst;
            swi_out.push_back(dst);
        }
        cur = add_linear(swi_out, n_hidden, use_bias, cur, {});
    }

    auto final_norm = add_rmsnorm(cur);
    std::vector<uint32_t> logit_drawers;
    for (uint32_t b = 0; b < tok.B_V; ++b) {
        logit_drawers.push_back(tier.S_cap - tok.B_V + b);
    }
    const uint32_t lm_lin_start = next_lin;
    (void)add_linear(final_norm, tok.B_V, false, {}, logit_drawers,
                     force_deterministic_non_eos ? 0 : 512);
    if (force_deterministic_non_eos) {
        // Force non-EOS argmax token 3 at every step so response length == max_new_tokens deterministically.
        m.beta[static_cast<size_t>(lm_lin_start) * D + 3U] = 50000;
    }

    m.validate(tok);
    return m;
}

std::vector<BatchRequestSpec> build_batch_requests(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    std::span<const std::pair<std::vector<uint32_t>, uint32_t>> prompt_and_max_new,
    uint8_t nonce_seed_base) {
    std::vector<BatchRequestSpec> reqs;
    reqs.reserve(prompt_and_max_new.size());
    for (size_t b = 0; b < prompt_and_max_new.size(); ++b) {
        const auto& [prompt, max_new] = prompt_and_max_new[b];
        const auto gen = generate_greedy_cpu(model, tok, prompt, max_new);
        ARCHZKP_CHECK(!gen.response_tokens.empty() && gen.response_tokens.size() <= max_new);
        BatchRequestSpec spec;
        spec.prompt = prompt;
        spec.response = gen.response_tokens;
        spec.max_new_tokens = max_new;
        spec.client_nonce = make_det_seed(static_cast<uint8_t>(nonce_seed_base + b));
        reqs.push_back(std::move(spec));
    }
    return reqs;
}

std::vector<SessionDims> collect_batch_sdims(std::span<const BatchRequestSpec> reqs, uint32_t T_max) {
    std::vector<SessionDims> out;
    out.reserve(reqs.size());
    for (const auto& r : reqs) {
        out.push_back(SessionDims::compute(
            static_cast<uint32_t>(r.prompt.size()),
            static_cast<uint32_t>(r.response.size()),
            T_max));
    }
    return out;
}

// Test 1: Batch = 1, Batch = 4, and Batch = 9 (non-power-of-2 B!) end-to-end across all 3 regimes.
void test_batch_sizes_across_all_regimes(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(100U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto model = build_heterogeneous_model("TINY", tok, /*Mini-Llama=*/0, 7001ULL, false);

    const std::array<SecurityRegime, 3> regimes = {
        SecurityRegime::CA_D2,
        SecurityRegime::STRICT_D3,
        SecurityRegime::JOHNSON_OOD,
    };
    const std::array<uint32_t, 3> batch_sizes = {1U, 4U, 9U};

    for (const auto reg_enum : regimes) {
        const auto regime = RegimeParams::make_fast_test(reg_enum);
        const std::string rtag = regime_to_string(reg_enum);
        const fs::path dir = tmp_root / ("sizes_" + rtag);
        fs::create_directories(dir);
        const std::string mvault = (dir / "master_vault").string();
        const std::string rvault = (dir / "replica_vault").string();

        const auto su = prove_setup(model, tok, mvault, /*max_links=*/2ULL, regime,
                                    make_det_seed(10), make_det_seed(11), true);
        const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
        const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault,
                                           /*replica_max_queries=*/4ULL, regime,
                                           make_det_seed(12), make_det_seed(13), true);
        const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

        for (size_t bi = 0; bi < batch_sizes.size(); ++bi) {
            const uint32_t B = batch_sizes[bi];
            std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs;
            specs.reserve(B);
            for (uint32_t b = 0; b < B; ++b) {
                std::vector<uint32_t> p = {
                    static_cast<uint32_t>(3U + (b % 7U)),
                    static_cast<uint32_t>(11U + ((b * 3U) % 13U)),
                    static_cast<uint32_t>(25U + ((b * 5U) % 19U)),
                };
                specs.emplace_back(std::move(p), 2U);
            }
            const auto reqs = build_batch_requests(model, tok, specs, static_cast<uint8_t>(20 + bi * 16));
            const auto sdims = collect_batch_sdims(reqs, tier.T_max);

            const auto res = prove_inference_batch(
                model, tok, lk.replica_cm, rvault, reqs, regime,
                make_det_seed(static_cast<uint8_t>(90 + bi)),
                make_det_seed(static_cast<uint8_t>(100 + bi)), true);

            ARCHZKP_CHECK(res.query_index == static_cast<uint64_t>(bi));
            ARCHZKP_CHECK(res.proof.protocol_version == "ARCHZKP-PROD-V3");
            ARCHZKP_CHECK(res.proof.batch_size == B);
            ARCHZKP_CHECK(res.proof.req_dims.size() == B);
            ARCHZKP_CHECK(res.proof.stage_a.size() == B);

            const auto wire = res.proof.to_bytes();
            ARCHZKP_CHECK(wire.size() >= 8U &&
                          std::string_view(reinterpret_cast<const char*>(wire.data()), 8U) == "AZKPBT03");
            const size_t sym_bytes = compute_symbolic_batch_inference_bytes(
                tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
            ARCHZKP_CHECK(res.proof_bytes == sym_bytes);
            ARCHZKP_CHECK(wire.size() == sym_bytes);

            const auto chained = verify_full_chain_batch(
                su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, reqs, res.proof, regime, &m_dig);
            ARCHZKP_CHECK(constant_time_digest_eq(chained, r_dig));

            const auto linked = verify_inference_batch_with_link(
                m_dig, su.master_cm, lk.replica_cm, lk.proof, tok, reqs, res.proof, regime);
            ARCHZKP_CHECK(constant_time_digest_eq(linked, r_dig));

            const auto parsed = BatchInferenceProof::from_bytes(
                wire, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, parsed, regime);

            std::cout << "[PASS] TINY Batch=" << B << " regime=" << rtag
                      << " |AZKPBT03|=" << wire.size() << " B (exact==symbolic)"
                      << " prove=" << std::fixed << std::setprecision(1) << res.prove_ms << " ms\n";
        }
    }
}

// Test 2: Heterogeneous SessionDims within ONE AZKPBT03 batch (T=4, T=8, T=16) + on-the-fly witness_gen_fn.
void test_heterogeneous_session_dims_in_one_batch(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(64U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto model = build_heterogeneous_model("TINY", tok, /*Mini-Qwen2=*/1, 7002ULL,
                                                 /*force_deterministic_non_eos=*/true);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);

    const fs::path dir = tmp_root / "hetero_sdims";
    fs::create_directories(dir);
    const std::string mvault = (dir / "master_vault").string();
    const std::string rvault = (dir / "replica_vault").string();

    const auto su = prove_setup(model, tok, mvault, 2ULL, regime, make_det_seed(31), make_det_seed(32), true);
    const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
    const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault, 4ULL, regime,
                                       make_det_seed(33), make_det_seed(34), true);
    const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

    // Req 0: prompt=2, resp=2 -> L_seq=3, T=4
    // Req 1: prompt=5, resp=4 -> L_seq=8, T=8
    // Req 2: prompt=9, resp=8 -> L_seq=16, T=16
    const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs = {
        {{2U, 4U}, 2U},
        {{2U, 4U, 6U, 8U, 10U}, 4U},
        {{2U, 4U, 6U, 8U, 10U, 12U, 14U, 16U, 18U}, 8U},
    };
    const auto reqs = build_batch_requests(model, tok, specs, 40U);
    const auto sdims = collect_batch_sdims(reqs, tier.T_max);
    ARCHZKP_CHECK(sdims.size() == 3U);
    ARCHZKP_CHECK(sdims[0].prompt_len == 2U && sdims[0].response_len == 2U && sdims[0].T == 4U);
    ARCHZKP_CHECK(sdims[1].prompt_len == 5U && sdims[1].response_len == 4U && sdims[1].T == 8U);
    ARCHZKP_CHECK(sdims[2].prompt_len == 9U && sdims[2].response_len == 8U && sdims[2].T == 16U);

    // Also exercise sequential on-the-fly BatchWitnessGeneratorFn!
    size_t gen_calls = 0;
    BatchWitnessGeneratorFn gen_fn = [&](size_t idx) -> BatchWitnessBus {
        ++gen_calls;
        return run_batch_witness_cpu(model, tok, reqs[idx].prompt, reqs[idx].response,
                                     reqs[idx].max_new_tokens, true);
    };
    const auto res = prove_inference_batch(
        model, tok, lk.replica_cm, rvault, reqs, regime,
        make_det_seed(45), make_det_seed(46), true, nullptr, {}, gen_fn);
    ARCHZKP_CHECK(gen_calls == 3U);
    ARCHZKP_CHECK(res.proof_bytes == compute_symbolic_batch_inference_bytes(
                                         tier, tok_dims, sdims, lk.replica_cm.max_openings, regime));

    const auto chained = verify_full_chain_batch(
        su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, reqs, res.proof, regime, &m_dig);
    ARCHZKP_CHECK(constant_time_digest_eq(chained, r_dig));

    std::cout << "[PASS] Heterogeneous SessionDims in single AZKPBT03 batch (T=4, T=8, T=16; |proof|="
              << res.proof_bytes << " B)\n";
}

// Test 3: Single Quota Unit Enforcement (B=4 consumes 1 quota unit, QuotaExhaustedError at max_queries).
void test_single_quota_unit_enforcement(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(64U, 16U, /*eos_id=*/1U);
    const auto model = build_heterogeneous_model("TINY", tok, /*Mini-Llama=*/0, 7003ULL, true);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::CA_D2);

    const fs::path dir = tmp_root / "quota_unit";
    fs::create_directories(dir);
    const std::string mvault = (dir / "master_vault").string();
    const std::string rvault = (dir / "replica_vault").string();

    const auto su = prove_setup(model, tok, mvault, 2ULL, regime, make_det_seed(51), make_det_seed(52), false);
    const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
    const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault,
                                       /*replica_max_queries=*/2ULL, regime,
                                       make_det_seed(53), make_det_seed(54), false);
    const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

    const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs = {
        {{2U, 3U}, 1U},
        {{4U, 5U}, 1U},
        {{6U, 7U}, 1U},
        {{8U, 9U}, 1U},
    };
    const auto reqs = build_batch_requests(model, tok, specs, 60U);

    const ModelVault vault(rvault);
    ARCHZKP_CHECK(vault.used_queries() == 0ULL && vault.max_queries() == 2ULL);

    // Batch #0 (B = 4): used_queries must increment by 1 (NOT 4)!
    const auto res0 = prove_inference_batch(
        model, tok, lk.replica_cm, rvault, reqs, regime, make_det_seed(65), make_det_seed(66), false);
    ARCHZKP_CHECK(res0.query_index == 0ULL);
    ARCHZKP_CHECK(vault.used_queries() == 1ULL);
    verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, res0.proof, regime);

    // Batch #1 (B = 4): used_queries becomes 2 == max_queries
    const auto res1 = prove_inference_batch(
        model, tok, lk.replica_cm, rvault, reqs, regime, make_det_seed(67), make_det_seed(68), false);
    ARCHZKP_CHECK(res1.query_index == 1ULL);
    ARCHZKP_CHECK(vault.used_queries() == 2ULL);
    verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, res1.proof, regime);

    // Batch #2 (used_queries == max_queries): MUST throw QuotaExhaustedError!
    ARCHZKP_CHECK(expect_throws_type<QuotaExhaustedError>([&]() {
        (void)prove_inference_batch(
            model, tok, lk.replica_cm, rvault, reqs, regime, make_det_seed(69), make_det_seed(70), false);
    }));
    ARCHZKP_CHECK(vault.used_queries() == 2ULL);

    std::cout << "[PASS] Single Quota Unit Enforcement (B=4 incremented used_queries by 1; QuotaExhaustedError at cap)\n";
}

// Test 4: 0-Bit Architecture-Hiding Symbolic Byte Manifest across Mini-Llama vs Mini-Qwen3 inside TINY.
void test_zero_bit_architecture_hiding_batch(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(100U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);

    const auto model_llama = build_heterogeneous_model("TINY", tok, /*Mini-Llama=*/0, 7100ULL, true);
    const auto model_qwen3 = build_heterogeneous_model("TINY", tok, /*Mini-Qwen3=*/2, 7200ULL, true);

    const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs = {
        {{2U, 4U}, 2U},
        {{5U, 7U, 9U, 11U, 13U}, 4U},
        {{10U, 20U, 30U}, 1U},
    };

    for (const auto reg_enum : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3, SecurityRegime::JOHNSON_OOD}) {
        const auto regime = RegimeParams::make_fast_test(reg_enum);
        const std::string rtag = regime_to_string(reg_enum);

        auto prove_for = [&](const StaticModelBundle& m, const std::string& tag, uint8_t sbase) -> BatchInferenceProof {
            const fs::path dir = tmp_root / ("hide_" + rtag + "_" + tag);
            fs::create_directories(dir);
            const std::string mv = (dir / "mv").string();
            const std::string rv = (dir / "rv").string();
            const auto su = prove_setup(m, tok, mv, 2ULL, regime,
                                        make_det_seed(sbase), make_det_seed(static_cast<uint8_t>(sbase + 1)), false);
            const auto md = verify_setup(su.master_cm, tok, su.proof, regime);
            const auto lk = prove_replica_link(m, su.master_cm, mv, rv, 4ULL, regime,
                                               make_det_seed(static_cast<uint8_t>(sbase + 2)),
                                               make_det_seed(static_cast<uint8_t>(sbase + 3)), false);
            const auto reqs = build_batch_requests(m, tok, specs, static_cast<uint8_t>(sbase + 10));
            const auto res = prove_inference_batch(
                m, tok, lk.replica_cm, rv, reqs, regime,
                make_det_seed(static_cast<uint8_t>(sbase + 4)),
                make_det_seed(static_cast<uint8_t>(sbase + 5)), false);
            const auto rd = verify_full_chain_batch(
                su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, reqs, res.proof, regime, &md);
            ARCHZKP_CHECK(constant_time_digest_eq(rd, lk.replica_digest));
            return res.proof;
        };

        const auto proof_llama = prove_for(model_llama, "llama", 120U);
        const auto proof_qwen3 = prove_for(model_qwen3, "qwen3", 140U);

        const auto reqs_ref = build_batch_requests(model_llama, tok, specs, 130U);
        const auto sdims_ref = collect_batch_sdims(reqs_ref, tier.T_max);
        const size_t sym = compute_symbolic_batch_inference_bytes(tier, tok_dims, sdims_ref, 5ULL, regime);

        const size_t sz_llama = proof_llama.to_bytes().size();
        const size_t sz_qwen3 = proof_qwen3.to_bytes().size();
        ARCHZKP_CHECK(sz_llama == sym);
        ARCHZKP_CHECK(sz_qwen3 == sym);
        ARCHZKP_CHECK(sz_llama == sz_qwen3);

        std::cout << "[PASS] 0-Bit Architecture-Hiding Batch Manifest (regime=" << rtag
                  << ", Mini-Llama==" << sz_llama << " B == Mini-Qwen3==" << sz_qwen3
                  << " B == symbolic)\n";
    }
}

// Test 5: Serialization Round-Trip & Comprehensive Adversarial Tamper Rejection.
void test_serialization_and_adversarial_tampers(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(64U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto model = build_heterogeneous_model("TINY", tok, /*Mini-Llama=*/0, 7300ULL, true);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);

    const fs::path dir = tmp_root / "tampers";
    fs::create_directories(dir);
    const std::string mvault = (dir / "master_vault").string();
    const std::string rvault = (dir / "replica_vault").string();

    const auto su = prove_setup(model, tok, mvault, 2ULL, regime, make_det_seed(160), make_det_seed(161), false);
    const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
    const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault, 4ULL, regime,
                                       make_det_seed(162), make_det_seed(163), false);
    const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

    const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs = {
        {{2U, 5U}, 2U},
        {{7U, 11U, 13U}, 2U},
        {{17U, 19U}, 1U},
    };
    const auto reqs = build_batch_requests(model, tok, specs, 170U);
    const auto sdims = collect_batch_sdims(reqs, tier.T_max);

    const auto res = prove_inference_batch(
        model, tok, lk.replica_cm, rvault, reqs, regime, make_det_seed(180), make_det_seed(181), false);

    // 5a. to_bytes -> from_bytes & save_to_file -> load_from_file round-trip
    const auto wire = res.proof.to_bytes();
    const auto parsed = BatchInferenceProof::from_bytes(
        wire, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
    verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, parsed, regime);

    const std::string pf_path = (dir / "batch_ok.bin").string();
    res.proof.save_to_file(pf_path);
    const auto loaded = BatchInferenceProof::load_from_file(
        pf_path, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
    verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, loaded, regime);

    // Trailing byte must be rejected by from_bytes
    {
        auto wire_extra = wire;
        wire_extra.push_back(0x00U);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)BatchInferenceProof::from_bytes(
                wire_extra, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
        }));
    }

    // 5b. Tamper t_bridge_root & t_bridge_static_ood -> REJECTED
    {
        ARCHZKP_CHECK(res.proof.t_bridge_static_ood.size() == 1U);

        auto bad = res.proof;
        bad.t_bridge_root[0] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad, regime);
        }));

        auto bad_ood = res.proof;
        bad_ood.t_bridge_static_ood[0] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_ood, regime);
        }));

        auto bad_ood_len = res.proof;
        bad_ood_len.t_bridge_static_ood.clear();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_ood_len, regime);
        }));
    }

    // 5b2. Enforce MAX_BATCH_INFER_SIZE_JOHNSON = 256 for 128-bit production JOHNSON_OOD only
    {
        const auto prod_j = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28U);
        const auto prod_ca = RegimeParams::make_production(SecurityRegime::CA_D2, 28U);
        const auto fast_j = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
        const std::vector<SessionDims> sdims_256(MAX_BATCH_INFER_SIZE_JOHNSON, sdims[0]);
        const std::vector<SessionDims> sdims_257(MAX_BATCH_INFER_SIZE_JOHNSON + 1U, sdims[0]);

        ARCHZKP_CHECK(compute_symbolic_batch_inference_bytes(
                          tier, tok_dims, sdims_256, lk.replica_cm.max_openings, prod_j) > 0ULL);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)compute_symbolic_batch_inference_bytes(
                tier, tok_dims, sdims_257, lk.replica_cm.max_openings, prod_j);
        }));
        ARCHZKP_CHECK(compute_symbolic_batch_inference_bytes(
                          tier, tok_dims, sdims_257, lk.replica_cm.max_openings, prod_ca) > 0ULL);
        ARCHZKP_CHECK(compute_symbolic_batch_inference_bytes(
                          tier, tok_dims, sdims_257, lk.replica_cm.max_openings, fast_j) > 0ULL);
    }

    // 5c. Tamper stage_b_mask_root -> REJECTED
    {
        auto bad = res.proof;
        bad.stage_b_mask_root[7] ^= 0x80U;
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad, regime);
        }));
    }

    // 5d. Tamper stage_a[b].shown_0 (alone, or shifted with Stage A / Stage B tau_init) -> REJECTED
    {
        auto bad_alone = res.proof;
        bad_alone.stage_a[0].shown_0 += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_alone, regime);
        }));

        auto bad_shift_a = res.proof;
        bad_shift_a.stage_a[1].shown_0 += ExtField::one();
        bad_shift_a.stage_a[1].online_pcs_proof.tau_init += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_shift_a, regime);
        }));

        auto bad_shift_b = res.proof;
        bad_shift_b.stage_a[0].shown_0 += ExtField::one();
        bad_shift_b.stage_b_pcs_proof.tau_init -= ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_shift_b, regime);
        }));
    }

    // 5e. Swap requests[0] and requests[1] -> REJECTED
    {
        auto swapped_reqs = reqs;
        std::swap(swapped_reqs[0], swapped_reqs[1]);
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, swapped_reqs, res.proof, regime);
        }));
    }

    // 5f. Mutate client_nonce[b] -> REJECTED
    {
        auto bad_reqs = reqs;
        bad_reqs[1].client_nonce[15] ^= 0x04U;
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, bad_reqs, res.proof, regime);
        }));
    }

    // 5g. Mutate stage_a[b].online_pcs_proof -> REJECTED
    {
        auto bad = res.proof;
        bad.stage_a[2].online_pcs_proof.tau_init += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad, regime);
        }));

        auto bad_pow = res.proof;
        bad_pow.stage_a[0].online_pcs_proof.pow_nonce ^= 0x01ULL;
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad_pow, regime);
        }));
    }

    // 5h. Mutate stage_b_pcs_proof (struct field & tail wire byte) -> REJECTED
    {
        auto bad = res.proof;
        bad.stage_b_pcs_proof.tau_init += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, bad, regime);
        }));

        auto wire_bad_b = wire;
        wire_bad_b[wire_bad_b.size() - 19U] ^= 0x02U;
        ARCHZKP_CHECK(expect_throws([&]() {
            const auto p = BatchInferenceProof::from_bytes(
                wire_bad_b, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
            verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, p, regime);
        }));
    }

    // 5i. Pass master_cm (!is_replica) instead of replica_cm -> REJECTED in both prove & verify
    {
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_inference_batch(
                model, tok, su.master_cm, mvault, reqs, regime, make_det_seed(185), make_det_seed(186), false);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference_batch(m_dig, su.master_cm, tok, reqs, res.proof, regime);
        }));
    }

    std::cout << "[PASS] Serialization round-trip & all adversarial tamper rejections passed!\n";
}

// Test 6: Deterministic bit-exact parity for ARCHZKP_STRICT_G8_TIMING=1 vs 0 (skip_idle)
// across both single AZKPIN03 (`prove_inference`) and B=4 AZKPBT03 (`prove_inference_batch`).
void test_strict_g8_timing_bit_exact_parity(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(64U, 16U, /*eos_id=*/1U);
    const auto model = build_heterogeneous_model("TINY", tok, /*Mini-Llama=*/0, 7400ULL, true);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);

    const fs::path dir = tmp_root / "strict_g8_parity";
    fs::create_directories(dir);
    const std::string mvault = (dir / "master_vault").string();
    const fs::path rvault_src = dir / "replica_vault_src";

    const auto su = prove_setup(model, tok, mvault, 2ULL, regime, make_det_seed(201), make_det_seed(202), true);
    const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
    const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault_src.string(), 4ULL, regime,
                                       make_det_seed(203), make_det_seed(204), true);
    const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

    const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> specs = {
        {{2U, 4U, 6U}, 2U},
        {{3U, 5U, 7U}, 2U},
        {{8U, 10U, 12U}, 2U},
        {{14U, 16U, 18U}, 2U},
    };
    const auto reqs = build_batch_requests(model, tok, specs, 210U);
    ARCHZKP_CHECK(reqs.size() == 4U);

    auto clone_vault = [&](const std::string& name) -> std::string {
        const fs::path dst = dir / name;
        fs::copy(rvault_src, dst, fs::copy_options::recursive);
        return dst.string();
    };

    const Seed256 single_prf = make_det_seed(221);
    const Seed256 single_sess = make_det_seed(222);
    const Seed256 batch_prf = make_det_seed(223);
    const Seed256 batch_sess = make_det_seed(224);

    // 6a. Single AZKPIN03 parity: ARCHZKP_STRICT_G8_TIMING=0 vs 1
    std::vector<uint8_t> single_wire_0;
    std::vector<uint8_t> single_wire_1;
    {
        const std::string rv0 = clone_vault("rv_single_0");
        ScopedEnvVar env("ARCHZKP_STRICT_G8_TIMING", "0");
        const auto res0 = prove_inference(
            model, tok, lk.replica_cm, rv0,
            reqs[0].prompt, reqs[0].response, reqs[0].max_new_tokens, reqs[0].client_nonce,
            regime, single_prf, single_sess, true);
        verify_inference(r_dig, lk.replica_cm, tok,
                         reqs[0].prompt, reqs[0].response, reqs[0].max_new_tokens, reqs[0].client_nonce,
                         res0.proof, regime);
        single_wire_0 = res0.proof.to_bytes();
    }
    {
        const std::string rv1 = clone_vault("rv_single_1");
        ScopedEnvVar env("ARCHZKP_STRICT_G8_TIMING", "1");
        const auto res1 = prove_inference(
            model, tok, lk.replica_cm, rv1,
            reqs[0].prompt, reqs[0].response, reqs[0].max_new_tokens, reqs[0].client_nonce,
            regime, single_prf, single_sess, true);
        verify_inference(r_dig, lk.replica_cm, tok,
                         reqs[0].prompt, reqs[0].response, reqs[0].max_new_tokens, reqs[0].client_nonce,
                         res1.proof, regime);
        single_wire_1 = res1.proof.to_bytes();
    }
    ARCHZKP_CHECK(single_wire_0.size() >= 8U &&
                  std::string_view(reinterpret_cast<const char*>(single_wire_0.data()), 8U) == "AZKPIN03");
    ARCHZKP_CHECK(single_wire_0 == single_wire_1);

    // 6b. Batch B=4 AZKPBT03 parity: ARCHZKP_STRICT_G8_TIMING=0 vs 1
    // Note: prove_inference_batch intentionally draws fresh OS-CSPRNG hedging (`os_hedge`) per call
    // for zero-knowledge bridge-mask safety, so the two proofs have identical exact wire length and
    // both verify cleanly against the same replica digest while remaining freshly hedged.
    std::vector<uint8_t> batch_wire_0;
    std::vector<uint8_t> batch_wire_1;
    {
        const std::string rv0 = clone_vault("rv_batch_0");
        ScopedEnvVar env("ARCHZKP_STRICT_G8_TIMING", "0");
        const auto res0 = prove_inference_batch(
            model, tok, lk.replica_cm, rv0, reqs, regime, batch_prf, batch_sess, true);
        verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, res0.proof, regime);
        batch_wire_0 = res0.proof.to_bytes();
    }
    {
        const std::string rv1 = clone_vault("rv_batch_1");
        ScopedEnvVar env("ARCHZKP_STRICT_G8_TIMING", "1");
        const auto res1 = prove_inference_batch(
            model, tok, lk.replica_cm, rv1, reqs, regime, batch_prf, batch_sess, true);
        verify_inference_batch(r_dig, lk.replica_cm, tok, reqs, res1.proof, regime);
        batch_wire_1 = res1.proof.to_bytes();
    }
    ARCHZKP_CHECK(batch_wire_0.size() >= 8U &&
                  std::string_view(reinterpret_cast<const char*>(batch_wire_0.data()), 8U) == "AZKPBT03");
    ARCHZKP_CHECK(batch_wire_0.size() == batch_wire_1.size());
    ARCHZKP_CHECK(batch_wire_0 != batch_wire_1);  // Fresh OS-CSPRNG os_hedge per batch call

    std::cout << "[PASS] strict_g8 parity (ARCHZKP_STRICT_G8_TIMING=1 vs 0: "
              << "AZKPIN03=" << single_wire_0.size() << " B 100% byte-identical, "
              << "AZKPBT03[B=4]=" << batch_wire_0.size() << " B both verified & freshly hedged)\n";
}

}  // namespace

int main() {
    try {
        const uint64_t pid =
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid());
#else
            0ULL;
#endif
        const fs::path tmp_root = fs::temp_directory_path() /
                                  ("archzkp_test_m7_" + std::to_string(pid) + "_" +
                                   std::to_string(
                                       std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(tmp_root);

        std::cout << "=== Milestone M7 Direct Batch = B & V3 Verification Suite ===\n";
        test_batch_sizes_across_all_regimes(tmp_root);
        test_heterogeneous_session_dims_in_one_batch(tmp_root);
        test_single_quota_unit_enforcement(tmp_root);
        test_zero_bit_architecture_hiding_batch(tmp_root);
        test_serialization_and_adversarial_tampers(tmp_root);
        test_strict_g8_timing_bit_exact_parity(tmp_root);

        fs::remove_all(tmp_root);
        std::cout << "\nALL M7 BATCH = B & V3 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "\n[FAIL] test_m7_batch_v3: " << ex.what() << "\n";
        return 1;
    }
}
