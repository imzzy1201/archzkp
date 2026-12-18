#include "archzkp/protocol/protocol.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32) && defined(ARCHZKP_CUDA_ENABLED)
#include <process.h>
#elif !defined(_WIN32)
#include <unistd.h>
#if defined(ARCHZKP_CUDA_ENABLED)
#include <sys/wait.h>
#endif
#endif

namespace {

using namespace archzkp;
namespace fs = std::filesystem;

Seed256 make_det_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 73U + i * 31U + 17U) & 0xFFU);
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
//   arch_kind == 1: Mini-Qwen2 (1 layer, QKV+MLP biases, SWA W_swa = 2 exercising b_out==1!, wider FFN)
//   arch_kind == 2: Mini-Qwen3 (2 layers, QK-Norm RMSNorm groups, different drawer/slot occupancy)
StaticModelBundle build_heterogeneous_model(const std::string& tier_id,
                                            const TokenizerSpec& tok,
                                            int arch_kind,
                                            uint64_t seed,
                                            bool force_logit_tie = false) {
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
    uint32_t next_grp = 1U;  // Group 0 stays idle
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
        // Use slightly larger amplitude on MLP gate to exercise SiLU clamping regimes too!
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
    (void)add_linear(final_norm, tok.B_V, false, {}, logit_drawers, force_logit_tie ? 0 : 512);
    if (force_logit_tie) {
        // Set exact tie at tokens 3 and 7 (both logit == 50000), all others == 0 -> smallest-index argmax MUST be 3!
        m.beta[static_cast<size_t>(lm_lin_start) * D + 3U] = 50000;
        m.beta[static_cast<size_t>(lm_lin_start) * D + 7U] = 50000;
    }

    m.validate(tok);
    return m;
}

#if defined(ARCHZKP_CUDA_ENABLED)
void test_tree1_pack_vram_estimate() {
    const auto regime = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD);
    auto need = [&](const char* id, uint32_t T) {
        const auto tier = TierConfig::get(id);
        const auto tok = TokenizerDims::from_v_tok(128256U, tier.D);
        const auto dims = SessionDims::compute(T - 1U, 1U, tier.T_max);
        const auto plan = OnlinePoolPlan::build(tier, tok, dims, 1ULL + tier.Q_rep_default, regime);
        return cuda::cuda_tree1_native_pack_vram_bytes(tier, T, plan);
    };
    // The admission estimate includes the native slab and pack/fold scratch.
    constexpr size_t gib = 1ULL << 30U;
    const size_t eight_128 = need("8B", 128U), eight_256 = need("8B", 256U);
    const size_t three_256 = need("3B", 256U);
    ARCHZKP_CHECK(eight_128 > 18 * gib && eight_128 < 24 * gib);
    ARCHZKP_CHECK(eight_256 > 38 * gib && eight_256 < 46 * gib);
    ARCHZKP_CHECK(three_256 > 27 * gib && three_256 < 34 * gib);
}

void test_fixed_seed_pool_proofs(const fs::path& dir, const std::string& tier_id,
                                 bool tight_vram) {
    fs::create_directories(dir);
    const auto tok = make_tokenizer(64U, 16U);
    auto model = build_heterogeneous_model(tier_id, tok, 0, 9032ULL, true);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    // SMALL spans several producer tiles even when the linear tile is 256K cells.
    const std::vector<uint32_t> prompt(tier_id == "SMALL" ? 64U : 5U, 4U);
    const std::vector<uint32_t> response{3U};
    const auto nonce = make_det_seed(219);
    const std::string master = (dir / "master").string(), replica = (dir / "replica").string();
    const auto su = prove_setup(model, tok, master, 1ULL, regime,
                                make_det_seed(220), make_det_seed(221), false);
    const auto lk = prove_replica_link(model, su.master_cm, master, replica, 1ULL, regime,
                                       make_det_seed(222), make_det_seed(223), false);
    const auto header = ModelVault(replica).load();
    const auto bus = run_batch_witness_cpu(model, tok, prompt, response, 1U, true);
    const auto tree = commit_static_master_tree(model, header.prf_seed, lk.replica_cm.max_openings,
                                                regime, false);
    auto prove = [&](const std::string& vault, bool prefer_cuda) {
        const auto inf = prove_inference(model, tok, lk.replica_cm, vault, prompt, response, 1U,
            nonce, regime, make_det_seed(224), make_det_seed(225), prefer_cuda, &tree, &bus);
        ARCHZKP_CHECK(inf.query_index == 0);
        return inf.proof;
    };
    const auto cpu_bytes = prove(replica, false).to_bytes();
    auto check = [&](const std::string& vault) {
        ModelVault(vault).create(header);
        const auto proof = prove(vault, true);
        ARCHZKP_CHECK(proof.to_bytes() == cpu_bytes);
        const auto digest = verify_full_chain(su.master_cm, su.proof, lk.replica_cm, lk.proof, tok,
            prompt, response, 1U, nonce, proof, regime, &su.master_digest);
        ARCHZKP_CHECK(digest == lk.replica_digest);
    };
    if (!tight_vram) {
        const auto sdims = SessionDims::compute(
            static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);
        const auto plan = OnlinePoolPlan::build(model.tier, TokenizerDims::from_v_tok(tok.V_tok, tok.D),
                                                sdims, lk.replica_cm.max_openings, regime);
        std::vector<int32_t> logits;
        std::shared_ptr<const CompactFpRowSource> source;
        cuda::GpuTree1FnPlanes planes;
        ARCHZKP_CHECK(cuda::cuda_pack_tree1_compact(model, tok, bus, plan, sdims.prompt_len,
            sdims.response_len, logits, source, planes));
    }
    check((dir / "cuda").string());
    if (tight_vram) {
        model.release_w_packed();
        ARCHZKP_CHECK(model.w_packed_empty() && tree.has_compact_source());
        check((dir / "released").string());
    }
    std::cout << "[PASS] " << tier_id << (tight_vram ? " capped Pool 2 fallback" : " batched Tree 1")
              << " proof matches CPU bytes and passes full verification\n";
}

void test_pool2_tight_vram(const fs::path& dir) {
    // The CUDA VRAM envelope is initialized once per process.
#if defined(_WIN32)
    ARCHZKP_CHECK(_putenv_s("ARCHZKP_VRAM_CAP_MIB", "76") == 0);
#else
    ARCHZKP_CHECK(setenv("ARCHZKP_VRAM_CAP_MIB", "76", 1) == 0);
#endif
    if (!is_cuda_available()) {
        std::cout << "[SKIP] Pool 2 tight VRAM (no CUDA GPU)\n";
        return;
    }
    const size_t free = cuda::cuda_pools_free_vram_bytes();
    ARCHZKP_CHECK(free >= (64ULL << 20U) && free <= (76ULL << 20U));
    constexpr uint32_t D = 128, R = 2048;
    constexpr size_t cells = static_cast<size_t>(R) * D * D;
    const std::vector<uint8_t> weights(cells * 3ULL);
    const std::span<const uint8_t> packed(weights);
    using Codec = CompactFpRowSource::Codec;
    const CompactFpRowSource compact(R, D * D, {{0, cells, Codec::PACKED_INT20_SIGNED, packed}});
    const CompactFpRowSource generic(R, D * D, {
        {0, cells / 2, Codec::PACKED_INT20_SIGNED, packed.first(packed.size() / 2)},
        {cells / 2, cells / 2, Codec::PACKED_INT20_SIGNED, packed.last(packed.size() / 2)},
    });
    std::vector<uint32_t> first_op(R);
    for (uint32_t r = 0; r < R; ++r) first_op[r] = r;
    const std::vector<ExtField> eq(D, ExtField::one());
    const std::vector<ExtField> sentinel(R * D, ExtField::one());
    auto emb = sentinel, mm = sentinel;
    cuda::GpuLinBarCache cache;
    ARCHZKP_CHECK(!cuda::cuda_auth_fold_w_to_tree2(compact, 0, D, eq, eq, emb, mm, first_op, cache));
    ARCHZKP_CHECK(!cuda::cuda_auth_fold_w_to_tree2(generic, 0, D, eq, eq, emb, mm, first_op, cache));
    ARCHZKP_CHECK(!cuda::cuda_try_auth_fold_w_to_tree2(nullptr, packed, {}, D, eq, eq,
                                                     emb, mm, first_op, cache));
    ARCHZKP_CHECK(emb == sentinel && mm == sentinel && !cache.has_w_bar());
    test_fixed_seed_pool_proofs(dir, "TINY", true);
}

void run_pool2_tight_vram_test(const char* argv0) {
    const auto executable = fs::absolute(argv0).string();
#if defined(_WIN32)
    ARCHZKP_CHECK(_spawnl(_P_WAIT, executable.c_str(), "test_m5_e2e_pools", "--pool2-tight-vram",
                          static_cast<const char*>(nullptr)) == 0);
#else
    const pid_t child = ::fork();
    ARCHZKP_CHECK(child >= 0);
    if (child == 0) {
        ::execl(executable.c_str(), executable.c_str(), "--pool2-tight-vram", static_cast<char*>(nullptr));
        ::_exit(127);
    }
    int status = 0;
    ARCHZKP_CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
}

void test_cuda_stream_kernel_parity() {
    if (!is_cuda_available()) {
        std::cout << "[SKIP] CUDA pool stream kernel parity (no CUDA GPU)\n";
        return;
    }
    std::mt19937_64 rng(20260905ULL);
    auto rand_ext = [&]() {
        return ExtField(Fp(rng() % GOLDILOCKS_P), Fp(rng() % GOLDILOCKS_P), Fp(rng() % GOLDILOCKS_P));
    };

    const uint32_t R = 64, D = 16;
    std::vector<uint8_t> w_pack(static_cast<size_t>(R) * D * D * 3ULL);
    std::uniform_int_distribution<int32_t> dw(static_cast<int32_t>(INT20_MIN), static_cast<int32_t>(INT20_MAX));
    for (size_t i = 0; i < static_cast<size_t>(R) * D * D; ++i) {
        pack_int20(dw(rng), w_pack.data() + i * 3ULL);
    }
    std::vector<ExtField> eq_k(D), eq_c(D);
    for (uint32_t i = 0; i < D; ++i) {
        eq_k[i] = rand_ext();
        eq_c[i] = rand_ext();
    }

    std::vector<ExtField> cpu_rd(static_cast<size_t>(R) * D, ExtField::zero());
    std::vector<ExtField> cpu_r(R, ExtField::zero());
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t k = 0; k < D; ++k) {
            ExtField acc = ExtField::zero();
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t wv = unpack_i24_3bytes(w_pack.data() + ((static_cast<size_t>(r) * D + k) * D + c) * 3ULL);
                acc += eq_c[c] * Fp::from_signed(wv);
            }
            cpu_rd[static_cast<size_t>(r) * D + k] = acc;
            cpu_r[r] += eq_k[k] * acc;
        }
    }
    std::vector<ExtField> gpu_rd(static_cast<size_t>(R) * D), gpu_r(R);
    cuda::cuda_auth_fold_w_packed_1axis(w_pack, R, D, eq_c, gpu_rd);
    cuda::cuda_auth_fold_w_packed_2axis(w_pack, R, D, eq_k, eq_c, gpu_r);
    ARCHZKP_CHECK(cpu_rd == gpu_rd);
    ARCHZKP_CHECK(cpu_r == gpu_r);

    // Check packed host, packed resident, and generic compact ST_W reads.
    const std::span<const uint8_t> packed_bytes(w_pack);
    const size_t weight_count = static_cast<size_t>(R) * D * D;
    constexpr size_t weight_offset = 3U;
    using Codec = CompactFpRowSource::Codec;
    const CompactFpRowSource packed_source(1U, weight_count + weight_offset,
        {{weight_offset, weight_count, Codec::PACKED_INT20_SIGNED, packed_bytes}});
    std::vector<int32_t> decoded_weights(weight_count);
    for (size_t i = 0; i < weight_count; ++i) {
        decoded_weights[i] = unpack_i24_3bytes(w_pack.data() + 3U * i);
    }
    const auto i32_bytes = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(decoded_weights.data()),
                                                   decoded_weights.size() * sizeof(int32_t));
    const CompactFpRowSource generic_source(1U, weight_count + weight_offset,
        {{weight_offset, weight_count, Codec::I32_MOD_P, i32_bytes}});
    std::vector<uint32_t> first_op(R);
    for (uint32_t r = 0; r < R; ++r) first_op[r] = R - 1U - r;
    auto check_compact_fold = [&](const CompactFpRowSource& source) {
        std::vector<ExtField> emb(cpu_rd.size()), mm(cpu_rd.size());
        cuda::GpuLinBarCache cache;
        ARCHZKP_CHECK(cuda::cuda_auth_fold_w_to_tree2(
            source, weight_offset, D, eq_c, eq_c, emb, mm, first_op, cache));
        ARCHZKP_CHECK(emb == cpu_rd);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t k = 0; k < D; ++k) {
                ARCHZKP_CHECK(mm[first_op[r] * D + k] == cpu_rd[r * D + k]);
            }
        }
    };
    check_compact_fold(packed_source);
    ARCHZKP_CHECK(packed_source.try_promote_compact_to_device(0U));
    check_compact_fold(packed_source);
    check_compact_fold(generic_source);

    // SatRoundShift12 GPU parity including extreme +/- saturation corners
    const std::vector<int64_t> accs = {
        0LL, 2047LL, 2048LL, -2048LL, -2049LL, 123456789LL, -987654321LL,
        (1LL << 45), -(1LL << 45), (INT24_MAX << 12) + 5000LL, (INT24_MIN << 12) - 5000LL,
    };
    const size_t n = accs.size();
    std::vector<Fp> ylo(n), yhi(n), r(n), s(n), d0(n), d1(n), d2(n);
    cuda::cuda_sat_round_shift12_witness(accs, ylo, yhi, r, s, d0, d1, d2);
    const auto cpu_srs = generate_sat_round_shift12_witness(accs);
    ARCHZKP_CHECK(ylo == cpu_srs.y_lo);
    ARCHZKP_CHECK(yhi == cpu_srs.y_hi);
    ARCHZKP_CHECK(r == cpu_srs.r);
    ARCHZKP_CHECK(s == cpu_srs.s);
    ARCHZKP_CHECK(d0 == cpu_srs.d0);
    ARCHZKP_CHECK(d1 == cpu_srs.d1);
    ARCHZKP_CHECK(d2 == cpu_srs.d2);

    // Histogram GPU parity
    std::vector<Fp> vals(10000);
    std::vector<uint64_t> cpu_h(256, 0ULL), gpu_h(256, 0ULL);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint32_t b = static_cast<uint32_t>(rng() % 256ULL);
        vals[i] = Fp::from_raw_unchecked(b);
        cpu_h[b] += 1ULL;
    }
    cuda::cuda_accumulate_histogram_fp(vals, 256U, gpu_h);
    ARCHZKP_CHECK(cpu_h == gpu_h);
    std::cout << "[PASS] CUDA pool streaming kernels bit-exact CPU parity\n";
}
#endif

void test_tiny_heterogeneous_hiding_and_regimes(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(100U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);

    const std::array<const char*, 3> names = {"Mini-Llama", "Mini-Qwen2", "Mini-Qwen3"};
    std::vector<StaticModelBundle> models;
    for (int k = 0; k < 3; ++k) {
        models.push_back(build_heterogeneous_model("TINY", tok, k, 5000ULL + static_cast<uint64_t>(k) * 97ULL));
    }

    // Test ALL THREE V3 regimes: JOHNSON_OOD, CA_D2, and STRICT_D3 (pow=12 for speed)!
    const std::array<RegimeParams, 3> regimes = {
        RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, /*pow_bits=*/12U),
        RegimeParams::make_production(SecurityRegime::CA_D2, /*pow_bits=*/12U),
        RegimeParams::make_production(SecurityRegime::STRICT_D3, /*pow_bits=*/12U),
    };

    for (const auto& regime : regimes) {
        const std::string rtag = regime_to_string(regime.regime);
        const std::vector<uint32_t> prompt = {5U, 12U, 23U, 34U, 45U};
        const uint32_t max_new = 3U;

        std::array<size_t, 3> cm_sizes{};
        std::array<size_t, 3> setup_sizes{};
        std::array<size_t, 3> link_sizes{};
        std::array<size_t, 3> infer_sizes{};
        std::array<uint32_t, 3> resp_lens{};

        for (int k = 0; k < 3; ++k) {
            const fs::path dir = tmp_root / ("tiny_" + rtag + "_" + std::to_string(k));
            fs::create_directories(dir);
            const std::string mvault = (dir / "master_vault").string();
            const std::string rvault = (dir / "replica_vault").string();

            // 1. Offline Setup
            const auto su = prove_setup(models[k], tok, mvault, /*max_links=*/2ULL, regime,
                                        make_det_seed(static_cast<uint8_t>(10 + k)),
                                        make_det_seed(static_cast<uint8_t>(20 + k)), true);
            const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
            ARCHZKP_CHECK(constant_time_digest_eq(m_dig, su.master_digest));

            // 2. Replica Link
            const auto lk = prove_replica_link(models[k], su.master_cm, mvault, rvault,
                                               /*replica_max_queries=*/4ULL, regime,
                                               make_det_seed(static_cast<uint8_t>(30 + k)),
                                               make_det_seed(static_cast<uint8_t>(40 + k)), true);
            const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);
            ARCHZKP_CHECK(constant_time_digest_eq(r_dig, lk.replica_digest));

            // 3. Greedy generation (CPU, plus GPU parity if available)
            const auto gen_cpu = generate_greedy_cpu(models[k], tok, prompt, max_new);
            ARCHZKP_CHECK(gen_cpu.response_tokens.size() >= 1U && gen_cpu.response_tokens.size() <= max_new);
            if (cuda_vm_available()) {
                CudaVmEngine eng(models[k], tok, 32U);
                const auto gen_gpu = eng.generate_greedy(prompt, max_new);
                ARCHZKP_CHECK(gen_gpu.response_tokens == gen_cpu.response_tokens);
            }
            const auto& resp = gen_cpu.response_tokens;

            // 4. Online Inference Proof + Pure-CPU Verification + Full-Chain Verification
            const auto nonce = make_det_seed(static_cast<uint8_t>(50 + k));
            const auto inf = prove_inference(
                models[k], tok, lk.replica_cm, rvault, prompt, resp, max_new, nonce, regime,
                make_det_seed(static_cast<uint8_t>(60 + k)),
                make_det_seed(static_cast<uint8_t>(70 + k)), true);

            const auto t0 = std::chrono::steady_clock::now();
            const auto chained_dig = verify_full_chain(
                su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, prompt, resp, max_new,
                nonce, inf.proof, regime, &m_dig);
            const auto t1 = std::chrono::steady_clock::now();
            const double ver_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ARCHZKP_CHECK(constant_time_digest_eq(chained_dig, r_dig));

            // Wire round-trip & exact symbolic manifest match
            const auto sdims = SessionDims::compute(
                static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(resp.size()), tier.T_max);
            const size_t sym_infer = compute_symbolic_inference_bytes(
                tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
            const auto wire = inf.proof.to_bytes();
            ARCHZKP_CHECK(inf.proof.protocol_version == "ARCHZKP-PROD-V3");
            ARCHZKP_CHECK(wire.size() >= 8U &&
                          std::string_view(reinterpret_cast<const char*>(wire.data()), 8U) == "AZKPIN03");
            ARCHZKP_CHECK(wire.size() == sym_infer);

            const auto parsed = InferenceProof::from_bytes(
                wire, tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
            verify_inference(r_dig, lk.replica_cm, tok, prompt, resp, max_new, nonce, parsed, regime);

            // Check CPU-only prove also verifies cleanly (Query #1 on same replica!)
            const auto nonce2 = make_det_seed(static_cast<uint8_t>(80 + k));
            const auto inf_cpu = prove_inference(
                models[k], tok, lk.replica_cm, rvault, prompt, resp, max_new, nonce2, regime,
                make_det_seed(static_cast<uint8_t>(90 + k)),
                make_det_seed(static_cast<uint8_t>(100 + k)), /*prefer_cuda=*/false);
            ARCHZKP_CHECK(inf_cpu.query_index == 1ULL);
            verify_inference(r_dig, lk.replica_cm, tok, prompt, resp, max_new, nonce2, inf_cpu.proof, regime);

            if (k == 0 && regime.regime == SecurityRegime::JOHNSON_OOD) {
                auto model = models[k];
                const auto bus = run_batch_witness_cpu(model, tok, prompt, resp, max_new, true);
                const ModelVault vault(rvault);
                const auto static_tree = commit_static_master_tree(
                    model, vault.load().prf_seed, lk.replica_cm.max_openings, regime, true);
                ARCHZKP_CHECK(static_tree.has_compact_source());
                model.release_w_packed();
                ARCHZKP_CHECK(model.w_packed_empty());

#if defined(ARCHZKP_CUDA_ENABLED)
                if (is_cuda_available()) {
                    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, lk.replica_cm.max_openings, regime);
                    std::vector<int32_t> logits;
                    std::shared_ptr<const CompactFpRowSource> tree1;
                    cuda::GpuTree1FnPlanes planes;
                    ARCHZKP_CHECK(cuda::cuda_pack_tree1_compact(model, tok, bus, plan,
                        sdims.prompt_len, sdims.response_len, logits, tree1, planes));
                    const auto& x = plan.jagged_t1.slices[T1_X];
                    const auto segs = tree1->segments_in_range(x.start_offset, x.exact_elems);
                    ARCHZKP_CHECK(segs.size() == 1U && segs.front().codec == CompactFpRowSource::Codec::I32_MOD_P);
                    ARCHZKP_CHECK(segs.front().device_bytes != nullptr || !segs.front().bytes.empty());
                    std::array<Fp, 64> decoded{};
                    tree1->read_fp(x.start_offset, decoded);
                    for (size_t i = 0; i < decoded.size(); ++i) {
                        ARCHZKP_CHECK(decoded[i] == Fp::from_signed(bus.X[i]));
                    }
                }
#endif
                const auto nonce3 = make_det_seed(190);
                auto prove_from_bus = [&](const JointMasterTree* tree, const BatchWitnessBus* witness) {
                    return prove_inference(model, tok, lk.replica_cm, rvault, prompt, resp, max_new,
                        nonce3, regime, make_det_seed(191), make_det_seed(192), true, tree, witness);
                };
                ARCHZKP_CHECK(expect_throws([&]() { (void)prove_from_bus(&static_tree, nullptr); }));
                ARCHZKP_CHECK(expect_throws([&]() { (void)prove_from_bus(nullptr, &bus); }));
                ARCHZKP_CHECK(vault.used_queries() == 2ULL);

                const auto inf_released = prove_from_bus(&static_tree, &bus);
                ARCHZKP_CHECK(inf_released.query_index == 2ULL);
                const auto released_digest = verify_full_chain(
                    su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, prompt, resp, max_new,
                    nonce3, inf_released.proof, regime, &m_dig);
                ARCHZKP_CHECK(constant_time_digest_eq(released_digest, r_dig));
            }

            BinaryWriter w_cm, w_su, w_lk;
            lk.replica_cm.serialize(w_cm);
            su.proof.serialize(w_su);
            lk.proof.serialize(w_lk);
            cm_sizes[k] = w_cm.size();
            setup_sizes[k] = w_su.size();
            link_sizes[k] = w_lk.size();
            infer_sizes[k] = wire.size();
            resp_lens[k] = static_cast<uint32_t>(resp.size());

            ARCHZKP_CHECK(cm_sizes[k] == compute_symbolic_cm_bytes(tier, regime.regime));
            ARCHZKP_CHECK(setup_sizes[k] == compute_symbolic_setup_bytes(tier, su.master_cm.max_openings, regime));
            ARCHZKP_CHECK(link_sizes[k] == compute_symbolic_link_bytes(tier, su.master_cm.max_openings, lk.replica_cm.max_openings, regime));

            std::cout << "[PASS] TINY " << names[k] << " regime=" << rtag
                      << " |pi_infer|=" << wire.size() << " B (exact==symbolic)"
                      << " prove=" << std::fixed << std::setprecision(1) << inf.prove_ms << " ms"
                      << " full_verify=" << ver_ms << " ms\n";
        }

        // Cross-family byte-identical architecture hiding check (for identical session dims)
        ARCHZKP_CHECK(cm_sizes[0] == cm_sizes[1] && cm_sizes[1] == cm_sizes[2]);
        ARCHZKP_CHECK(setup_sizes[0] == setup_sizes[1] && setup_sizes[1] == setup_sizes[2]);
        ARCHZKP_CHECK(link_sizes[0] == link_sizes[1] && link_sizes[1] == link_sizes[2]);
        if (resp_lens[0] == resp_lens[1]) ARCHZKP_CHECK(infer_sizes[0] == infer_sizes[1]);
        if (resp_lens[1] == resp_lens[2]) ARCHZKP_CHECK(infer_sizes[1] == infer_sizes[2]);
        // Also verify symbolic OnlinePoolPlan V3 layered rates, coset-folded k_msg, and Jagged layout invariance:
        const auto sdims_ref = SessionDims::compute(static_cast<uint32_t>(prompt.size()), max_new, tier.T_max);
        const auto plan_ref = OnlinePoolPlan::build(tier, tok_dims, sdims_ref, 5ULL, regime);
        ARCHZKP_CHECK(plan_ref.tree0_layout.rate_inv == 8U);
        ARCHZKP_CHECK(plan_ref.tree1_layout.rate_inv == 4U);
        ARCHZKP_CHECK(plan_ref.tree2_layout.rate_inv == 4U);
        ARCHZKP_CHECK(plan_ref.tree3_layout.rate_inv == 4U);
        for (const JointMatrixLayout* lay : {&plan_ref.tree0_layout, &plan_ref.tree1_layout,
                                             &plan_ref.tree2_layout, &plan_ref.tree3_layout}) {
            if (lay->b_tail <= lay->k_data && lay->k_zk <= lay->k_data) {
                ARCHZKP_CHECK(lay->k_msg == lay->k_data);
            }
        }
        ARCHZKP_CHECK(plan_ref.jagged_t1.slices[T1_Z_LOGIT_K].exact_elems ==
                      static_cast<uint64_t>(sdims_ref.K_pad) * tok_dims.V_tok);
        std::cout << "[PASS] TINY Cross-Family Byte-Identical C_M/Setup/Link/Infer Manifest (regime=" << rtag
                  << ", V_tok=" << tok.V_tok << " < V_pad=" << tok.V_pad << " Jagged packed)\n";
    }
}

void test_t2_edge_case_and_eos_and_negative_tampers(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(64U, 16U, /*eos_id=*/1U);
    const auto tier = TierConfig::get("TINY");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto regime = RegimeParams::make_fast_test(SecurityRegime::CA_D2);

    // 1. Edge case: T = 2 (prompt_len=1, response_len=1, K_pad=1) AND exact Greedy tie-break!
    const auto tie_model = build_heterogeneous_model("TINY", tok, 0, 7777ULL, /*force_logit_tie=*/true);
    const fs::path dir = tmp_root / "neg_suite";
    fs::create_directories(dir);
    const std::string mvault = (dir / "master_vault").string();
    const std::string rvault = (dir / "replica_vault").string();

    const auto su = prove_setup(tie_model, tok, mvault, /*max_links=*/3ULL, regime,
                                make_det_seed(111), make_det_seed(112), true);
    const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
    const auto lk = prove_replica_link(tie_model, su.master_cm, mvault, rvault,
                                       /*replica_max_queries=*/2ULL, regime,
                                       make_det_seed(113), make_det_seed(114), true);
    const auto r_dig = verify_replica_link(m_dig, su.master_cm, lk.replica_cm, lk.proof, regime);

    const std::vector<uint32_t> prompt1 = {4U};
    const auto gen1 = generate_greedy_cpu(tie_model, tok, prompt1, 1U);
    ARCHZKP_CHECK(gen1.response_tokens.size() == 1U && gen1.response_tokens[0] == 3U);

    // Query #0 (T=2, K_pad=1, smallest-index tie winner = 3)
    const auto nonce0 = make_det_seed(120);
    const auto inf0 = prove_inference(
        tie_model, tok, lk.replica_cm, rvault, prompt1, {3U}, 1U, nonce0, regime,
        make_det_seed(121), make_det_seed(122), true);
    ARCHZKP_CHECK(inf0.query_index == 0ULL);
    verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, inf0.proof, regime);
    std::cout << "[PASS] T=2, K_pad=1 edge case + exact Greedy tie-break (winner=3 over tied=7)\n";

    // Negative T1: Wrong response token (non-argmax token 2)
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {2U}, 1U, nonce0, inf0.proof, regime);
    }));

    // Negative T2: Forged greedy tie-break (tied larger index 7 instead of smallest index 3!)
    ARCHZKP_CHECK(expect_throws([&]() {
        (void)run_batch_witness_cpu(tie_model, tok, prompt1, {7U}, 1U, true);
    }));
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {7U}, 1U, nonce0, inf0.proof, regime);
    }));

    // Negative T3: Reject direct online proving / verifying against sealed master C_{M,0} (!is_replica)
    ARCHZKP_CHECK(expect_throws([&]() {
        (void)prove_inference(tie_model, tok, su.master_cm, mvault, prompt1, {3U}, 1U, nonce0, regime,
                              make_det_seed(123), make_det_seed(124), false);
    }));
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(m_dig, su.master_cm, tok, prompt1, {3U}, 1U, nonce0, inf0.proof, regime);
    }));

    // Negative T4: Replayed / mutated 32B client_nonce
    Digest256 bad_nonce = nonce0;
    bad_nonce[17] ^= 0x01U;
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, bad_nonce, inf0.proof, regime);
    }));

    // Negative T5: Wrong expected_replica_digest
    Digest256 bad_dig = r_dig;
    bad_dig[0] ^= 0x80U;
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(bad_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, inf0.proof, regime);
    }));

    // Negative T6: Tampered ReplicaLinkProof / mismatched master_digest
    {
        auto bad_link = lk.proof;
        bad_link.link_mask_root[3] ^= 0xFFU;
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_inference_with_link(m_dig, su.master_cm, lk.replica_cm, bad_link,
                                             tok, prompt1, {3U}, 1U, nonce0, inf0.proof, regime);
        }));
    }

    // Negative T7: Tampered wire proof bytes (bit flip, trailing byte, non-canonical limb)
    {
        const auto sdims1 = SessionDims::compute(1U, 1U, tier.T_max);
        const auto wire = inf0.proof.to_bytes();

        // Trailing byte rejected
        auto wire_extra = wire;
        wire_extra.push_back(0x00U);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)InferenceProof::from_bytes(wire_extra, tier, tok_dims, sdims1, lk.replica_cm.max_openings, regime);
        }));

        // Flipped bit in tree1_root rejected
        auto wire_bad_root = wire;
        wire_bad_root[60] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() {
            const auto p = InferenceProof::from_bytes(wire_bad_root, tier, tok_dims, sdims1, lk.replica_cm.max_openings, regime);
            verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, p, regime);
        }));

        // Flipped bit near end (PCS proof) rejected
        auto wire_bad_pcs = wire;
        wire_bad_pcs[wire_bad_pcs.size() - 17] ^= 0x04U;
        ARCHZKP_CHECK(expect_throws([&]() {
            const auto p = InferenceProof::from_bytes(wire_bad_pcs, tier, tok_dims, sdims1, lk.replica_cm.max_openings, regime);
            verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, p, regime);
        }));

        // V2 Tamper T7b: Mutated LogUp* eval_sc_proof, pushforward_gkr, and JaggedReductionProof rejected!
        {
            auto bad_star_sc = inf0.proof;
            bad_star_sc.pools_proof.lu_fn_proof.eval_sc_proof.round_scalars[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, bad_star_sc, regime);
            }));

            auto bad_star_gkr = inf0.proof;
            bad_star_gkr.pools_proof.lu_fn_proof.pushforward_gkr.z_nz += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, bad_star_gkr, regime);
            }));

            auto bad_jagged = inf0.proof;
            bad_jagged.pools_proof.tree1_jagged_proof.dense_sc_proof.round_scalars[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, bad_jagged, regime);
            }));
        }
    }

    // Negative T8: Atomic ModelVault quota enforcement (max_queries = 2 -> Query #1 succeeds, Query #2 throws QuotaExhaustedError!)
    {
        const auto nonce1 = make_det_seed(130);
        const auto inf1 = prove_inference(
            tie_model, tok, lk.replica_cm, rvault, prompt1, {3U}, 1U, nonce1, regime,
            make_det_seed(131), make_det_seed(132), false);
        ARCHZKP_CHECK(inf1.query_index == 1ULL);
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce1, inf1.proof, regime);

        // 3rd query MUST throw QuotaExhaustedError!
        const auto nonce2 = make_det_seed(135);
        ARCHZKP_CHECK(expect_throws_type<QuotaExhaustedError>([&]() {
            (void)prove_inference(tie_model, tok, lk.replica_cm, rvault, prompt1, {3U}, 1U, nonce2, regime,
                                  make_det_seed(136), make_det_seed(137), false);
        }));
    }

    // Negative T9: Tampered TokenizerSpec valid_vocab (keeping old digest) rejected!
    {
        auto bad_tok = tok;
        bad_tok.valid_vocab[3] = 0U;
        ARCHZKP_CHECK(expect_throws([&]() {
            verify_inference(r_dig, lk.replica_cm, bad_tok, prompt1, {3U}, 1U, nonce0, inf0.proof, regime);
        }));
    }

    // Negative T10: Mutated model weight rejected against committed replica_cm!
    {
        const std::string rvault2 = (dir / "replica_vault2").string();
        const auto lk2 = prove_replica_link(tie_model, su.master_cm, mvault, rvault2, 2ULL, regime,
                                            make_det_seed(140), make_det_seed(141), false);
        auto mutated_model = tie_model;
        mutated_model.W_packed[16 * 16 * 3 + 5] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_inference(mutated_model, tok, lk2.replica_cm, rvault2, prompt1, {3U}, 1U,
                                  make_det_seed(142), regime, make_det_seed(143), make_det_seed(144), false);
        }));
    }

    // Negative T11: Illegal EOS continuation & over-max_new_tokens rejected!
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {1U, 3U}, 2U, nonce0, inf0.proof, regime);
    }));
    ARCHZKP_CHECK(expect_throws([&]() {
        verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U, 3U}, 1U, nonce0, inf0.proof, regime);
    }));

    // Negative T12 (M-1 defense-in-depth): Direct prove_online_pools / verify_online_pools MUST reject sealed master C_{M,0} (!is_replica)!
    {
        const auto mhdr = ModelVault(mvault).load();
        const auto master_tree = commit_static_master_tree(
            tie_model, mhdr.prf_seed, su.master_cm.max_openings, regime, false);
        const auto bus1 = run_batch_witness_cpu(tie_model, tok, prompt1, {3U}, 1U, true);
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_dir(DOMAIN_INFER_TRANSCRIPT);
            (void)prove_online_pools(
                tie_model, tok, master_tree, su.master_cm, bus1, prompt1, {3U}, regime,
                make_det_seed(151), make_det_seed(152), tr_dir, false);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_dir(DOMAIN_INFER_TRANSCRIPT);
            verify_online_pools(su.master_cm, tok, prompt1, {3U}, inf0.proof.pools_proof, regime, tr_dir);
        }));
    }

    // Negative T13 (L-2 strictness): replica_cm.max_openings != vault.max_queries + 1 rejected without burning quota!
    {
        const std::string rvault3 = (dir / "replica_vault3").string();
        const auto lk3 = prove_replica_link(tie_model, su.master_cm, mvault, rvault3, 4ULL, regime,
                                            make_det_seed(155), make_det_seed(156), false);
        const auto r3_dig = verify_replica_link(m_dig, su.master_cm, lk3.replica_cm, lk3.proof, regime);
        auto mismatch_cm = lk3.replica_cm;
        mismatch_cm.max_openings = 10ULL;  // vault has max_queries = 4 (expected max_openings = 5)
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_inference(tie_model, tok, mismatch_cm, rvault3, prompt1, {3U}, 1U,
                                  make_det_seed(157), regime, make_det_seed(158), make_det_seed(159), false);
        }));
        ARCHZKP_CHECK(ModelVault(rvault3).used_queries() == 0ULL);

        // Round-1 Audit Regression A: InferenceProof::load_from_file pre-allocation exact size rejection!
        {
            const auto sdims1 = SessionDims::compute(1U, 1U, tier.T_max);
            const std::string ok_pf = (dir / "infer_ok.bin").string();
            const std::string short_pf = (dir / "infer_short.bin").string();
            const std::string long_pf = (dir / "infer_long.bin").string();
            inf0.proof.save_to_file(ok_pf);

            // Note: inf0 was proved under lk.replica_cm (max_openings = 3)
            const auto loaded_inf = InferenceProof::load_from_file(
                ok_pf, tier, tok_dims, sdims1, lk.replica_cm.max_openings, regime);
            verify_inference(r_dig, lk.replica_cm, tok, prompt1, {3U}, 1U, nonce0, loaded_inf, regime);

            // Write wrong-sized files with bogus magic ('X') and verify load_file_exact rejects by byte size
            // BEFORE deserialize() even inspects the magic header!
            {
                std::ofstream ofs_s(short_pf, std::ios::binary);
                ofs_s.write("XXXXXXXX", 8);
            }
            {
                const auto raw_ok = inf0.proof.to_bytes();
                std::ofstream ofs_l(long_pf, std::ios::binary);
                ofs_l.write(reinterpret_cast<const char*>(raw_ok.data()), static_cast<std::streamsize>(raw_ok.size()));
                ofs_l.put('X');
            }
            for (const std::string& bad_p : {short_pf, long_pf}) {
                bool got_size_err = false;
                try {
                    (void)InferenceProof::load_from_file(
                        bad_p, tier, tok_dims, sdims1, lk.replica_cm.max_openings, regime);
                } catch (const std::runtime_error& ex) {
                    got_size_err = (std::string(ex.what()).find("File byte size mismatch") != std::string::npos);
                }
                ARCHZKP_CHECK(got_size_err);
            }
        }

        // Round-1 Audit Regression B: Hedged online_prf_seed & session_seed prevent two-time-pad mask recovery!
        // Three prove_inference calls on the SAME replica (rvault3) with IDENTICAL online_prf_seed & session_seed
        // and distinct client_nonces MUST produce completely distinct Tree 1 roots, B_0/B_1 blinders, and masks
        // (so (m_1 - m_2)/(lam_1 - lam_2) != (m_1 - m_3)/(lam_1 - lam_3)) and ALL THREE verify!
        {
            const Seed256 same_onl_seed = make_det_seed(180);
            const Seed256 same_sess_seed = make_det_seed(181);
            const Digest256 na = make_det_seed(182);
            const Digest256 nb = make_det_seed(183);
            const Digest256 nc = make_det_seed(184);

            const auto ia = prove_inference(tie_model, tok, lk3.replica_cm, rvault3, prompt1, {3U}, 1U,
                                            na, regime, same_onl_seed, same_sess_seed, false);
            const auto ib = prove_inference(tie_model, tok, lk3.replica_cm, rvault3, prompt1, {3U}, 1U,
                                            nb, regime, same_onl_seed, same_sess_seed, false);
            const auto ic = prove_inference(tie_model, tok, lk3.replica_cm, rvault3, prompt1, {3U}, 1U,
                                            nc, regime, same_onl_seed, same_sess_seed, false);

            ARCHZKP_CHECK(ia.query_index == 0ULL && ib.query_index == 1ULL && ic.query_index == 2ULL);
            verify_inference(r3_dig, lk3.replica_cm, tok, prompt1, {3U}, 1U, na, ia.proof, regime);
            verify_inference(r3_dig, lk3.replica_cm, tok, prompt1, {3U}, 1U, nb, ib.proof, regime);
            verify_inference(r3_dig, lk3.replica_cm, tok, prompt1, {3U}, 1U, nc, ic.proof, regime);

            const auto& pa = ia.proof.pools_proof;
            const auto& pb = ib.proof.pools_proof;
            const auto& pc = ic.proof.pools_proof;
            ARCHZKP_CHECK(pa.tree1_root != pb.tree1_root && pa.tree1_root != pc.tree1_root);
            ARCHZKP_CHECK(pa.pcs_proof.tree_proofs[1].b0_root != pb.pcs_proof.tree_proofs[1].b0_root);
            ARCHZKP_CHECK(pa.pcs_proof.m_blind != pb.pcs_proof.m_blind);

            // Check across ANY non-collinear pair of m_blind coordinates that (m_a - m_b) and (m_a - m_c)
            // are linearly independent (if B_1 and M were shared across queries, m_a - m_b = (lam_a - lam_b)*M
            // and m_a - m_c = (lam_a - lam_c)*M would be exact scalar multiples across ALL k_zk coordinates!).
            const auto& ma = pa.pcs_proof.m_blind;
            const auto& mb = pb.pcs_proof.m_blind;
            const auto& mc = pc.pcs_proof.m_blind;
            ARCHZKP_CHECK(ma.size() >= 16U);
            const ExtField d_ab0 = ma[0] - mb[0];
            const ExtField d_ac0 = ma[0] - mc[0];
            ARCHZKP_CHECK(!d_ab0.is_zero() && !d_ac0.is_zero());
            const ExtField ratio0 = d_ab0 * d_ac0.inv();
            size_t non_collinear = 0;
            for (size_t i = 1; i < ma.size(); ++i) {
                if ((ma[i] - mb[i]) != ratio0 * (ma[i] - mc[i])) {
                    ++non_collinear;
                }
            }
            ARCHZKP_CHECK(non_collinear + 1U == ma.size());
        }
    }

    std::cout << "[PASS] All 15 negative tamper, greedy-tie, hedged-ZK, load_file_exact, master-CM, nonce & EOS tests passed!\n";
}

void test_small_tier_e2e(const fs::path& tmp_root) {
    const auto tok = make_tokenizer(256U, 16U, /*eos_id=*/2U);
    const auto tier = TierConfig::get("SMALL");
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto model = build_heterogeneous_model("SMALL", tok, /*Mini-Qwen3=*/2, 9999ULL);

    for (const auto reg_enum : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
        const auto regime = RegimeParams::make_production(reg_enum, /*pow_bits=*/12U);
        const std::string rtag = regime_to_string(reg_enum);
        const fs::path dir = tmp_root / ("small_" + rtag);
        fs::create_directories(dir);
        const std::string mvault = (dir / "master_vault").string();
        const std::string rvault = (dir / "replica_vault").string();

        const auto su = prove_setup(model, tok, mvault, 2ULL, regime,
                                    make_det_seed(201), make_det_seed(202), true);
        const auto m_dig = verify_setup(su.master_cm, tok, su.proof, regime);
        const auto lk = prove_replica_link(model, su.master_cm, mvault, rvault, 4ULL, regime,
                                           make_det_seed(203), make_det_seed(204), true);

        const std::vector<uint32_t> prompt = {10U, 20U, 30U, 40U};
        const uint32_t max_new = 4U;
        const auto gen = generate_greedy_cpu(model, tok, prompt, max_new);
        const auto nonce = make_det_seed(205);

        const auto inf = prove_inference(
            model, tok, lk.replica_cm, rvault, prompt, gen.response_tokens, max_new,
            nonce, regime, make_det_seed(206), make_det_seed(207), true);

        const auto t0 = std::chrono::steady_clock::now();
        const auto r_dig = verify_full_chain(
            su.master_cm, su.proof, lk.replica_cm, lk.proof, tok, prompt,
            gen.response_tokens, max_new, nonce, inf.proof, regime, &m_dig);
        const auto t1 = std::chrono::steady_clock::now();
        const double ver_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ARCHZKP_CHECK(constant_time_digest_eq(r_dig, lk.replica_digest));

        const auto sdims = SessionDims::compute(
            static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(gen.response_tokens.size()), tier.T_max);
        ARCHZKP_CHECK(inf.proof_bytes == compute_symbolic_inference_bytes(
            tier, tok_dims, sdims, lk.replica_cm.max_openings, regime));

        std::cout << "[PASS] SMALL Mini-Qwen3 regime=" << rtag
                  << " T=" << sdims.T << " K_pad=" << sdims.K_pad
                  << " |pi_infer|=" << std::fixed << std::setprecision(3)
                  << (static_cast<double>(inf.proof_bytes) / (1024.0 * 1024.0)) << " MiB"
                  << " prove=" << std::setprecision(1) << inf.prove_ms << " ms"
                  << " full_verify=" << ver_ms << " ms\n";
    }
}

}  // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
    try {
        const uint64_t pid =
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid());
#else
            0ULL;
#endif
        const fs::path tmp_root = fs::temp_directory_path() /
                                  ("archzkp_test_m5_" + std::to_string(pid) + "_" +
                                   std::to_string(
                                       std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(tmp_root);

#if defined(ARCHZKP_CUDA_ENABLED)
        test_tree1_pack_vram_estimate();
        if (argc == 2 && std::string_view(argv[1]) == "--pool2-tight-vram") {
            test_pool2_tight_vram(tmp_root);
            fs::remove_all(tmp_root);
            return 0;
        }
        run_pool2_tight_vram_test(argv[0]);
        test_cuda_stream_kernel_parity();
        if (is_cuda_available()) {
            test_fixed_seed_pool_proofs(tmp_root / "batch_tiny", "TINY", false);
            test_fixed_seed_pool_proofs(tmp_root / "batch_small", "SMALL", false);
        }
#endif
        test_tiny_heterogeneous_hiding_and_regimes(tmp_root);
        test_t2_edge_case_and_eos_and_negative_tampers(tmp_root);
        test_small_tier_e2e(tmp_root);

        fs::remove_all(tmp_root);
        std::cout << "\nALL M5 E2E ONLINE 4-POOL TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "\n[FAIL] test_m5_e2e_pools: " << ex.what() << "\n";
        return 1;
    }
}
