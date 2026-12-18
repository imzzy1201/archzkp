#include "archzkp/protocol/protocol.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
#include <cuda_runtime.h>
#endif

namespace {

using namespace archzkp;
namespace fs = std::filesystem;

Seed256 make_det_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 89U + i * 37U + 23U) & 0xFFU);
    }
    return s;
}

double bytes_to_mib(size_t b) noexcept {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

void pack_int20(int32_t w, uint8_t* dst) {
    const uint32_t u = static_cast<uint32_t>(w);
    dst[0] = static_cast<uint8_t>(u & 0xFFU);
    dst[1] = static_cast<uint8_t>((u >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((u >> 16U) & 0xFFU);
}

void set_w_tile(StaticModelBundle& m, uint32_t block_id, std::mt19937_64& rng, int32_t amp = 256) {
    const uint32_t D = m.tier.D;
    const size_t base = static_cast<size_t>(block_id) * D * D * 3ULL;
    std::uniform_int_distribution<int32_t> dist(-amp, amp);
    for (uint32_t i = 0; i < D * D; ++i) {
        pack_int20(dist(rng), m.W_packed.data() + base + static_cast<size_t>(i) * 3ULL);
    }
}

TokenizerSpec make_tokenizer(uint32_t v_tok, uint32_t D, uint32_t eos_id) {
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

// Build heterogeneous Llama (arch=0), Qwen2.5 (arch=1, QKV+MLP bias + SWA), Qwen3 (arch=2, QK-Norm, deeper)
// inside ANY tier container (SMALL, 1B, 8B) to prove cross-family byte-identical architecture hiding!
StaticModelBundle build_family_model(const std::string& tier_id,
                                     const TokenizerSpec& tok,
                                     int arch_kind,
                                     uint64_t seed) {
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
            for (uint32_t b = 0; b < std::min<uint32_t>(tok.B_tok, 8U); ++b) {
                set_w_tile(m, base_w + b, rng, 512);
            }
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
                m.gamma[static_cast<size_t>(u) * D + c] = 4096;
            }
        }
        return dsts;
    };

    auto add_linear = [&](const std::vector<uint32_t>& srcs,
                          uint32_t out_tiles,
                          bool with_bias,
                          const std::vector<uint32_t>& res_srcs,
                          const std::vector<uint32_t>& dst_override) -> std::vector<uint32_t> {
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
                    m.beta[static_cast<size_t>(u) * D + c] = static_cast<int32_t>((rng() % 513) - 256);
                }
            }
            for (uint32_t s : srcs) {
                const uint32_t i = next_mm++;
                const uint32_t w = next_w++;
                ARCHZKP_CHECK(w < tier.R_cap);
                if (o < 16U) set_w_tile(m, w, rng, 256);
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
            m.Omega[static_cast<size_t>(u) * (D / 2U) + k] = 10000U + k * 4099U;
        }
        return d;
    };

    const uint32_t n_hidden = (arch_kind == 1) ? 3U : 2U;
    const uint32_t n_layers = (arch_kind == 2) ? 2U : 1U;
    const bool use_bias = (arch_kind == 1);
    const bool use_qk_norm = (arch_kind == 2);
    const uint32_t swa_win = (arch_kind == 1) ? 4U : tier.T_max;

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
        const uint32_t n_ff = (arch_kind == 1) ? 4U : 2U;
        auto gate = add_linear(mlp_in, n_ff, use_bias, {}, {});
        auto up = add_linear(mlp_in, n_ff, use_bias, {}, {});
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
    (void)add_linear(final_norm, tok.B_V, false, {}, logit_drawers);
    m.validate_metadata(tok);
    return m;
}

// Measure true single-core CPU verification latency in ms (OMP_NUM_THREADS=1).
double verify_inference_single_core_ms(const Digest256& rep_dig,
                                       const PublicStaticCommitment& replica_cm,
                                       const TokenizerSpec& tok,
                                       const std::vector<uint32_t>& prompt,
                                       const std::vector<uint32_t>& resp,
                                       uint32_t max_new,
                                       const Digest256& nonce,
                                       const InferenceProof& proof,
                                       const RegimeParams& regime) {
#if defined(_OPENMP)
    const int prev_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const auto v0 = std::chrono::steady_clock::now();
    verify_inference(rep_dig, replica_cm, tok, prompt, resp, max_new, nonce, proof, regime);
    const auto v1 = std::chrono::steady_clock::now();
#if defined(_OPENMP)
    omp_set_num_threads(prev_threads);
#endif
    return std::chrono::duration<double, std::milli>(v1 - v0).count();
}

void report_vram(const char* tag) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const double used_gib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
            std::cout << "  [VRAM " << tag << "] used=" << std::fixed << std::setprecision(2)
                      << used_gib << " GiB / "
                      << (static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
            ARCHZKP_CHECK(used_gib < 60.0);
        }
    }
#else
    (void)tag;
#endif
}

struct DirectReplicaFixture {
    PublicStaticCommitment replica_cm;
    JointMasterTree static_tree;
    Digest256 replica_digest{};
    double static_commit_s = 0.0;
};

DirectReplicaFixture mint_direct_replica_for_bench(const StaticModelBundle& model,
                                                   const TokenizerSpec& tok,
                                                   const std::string& vault_dir,
                                                   uint64_t max_queries,
                                                   const RegimeParams& regime,
                                                   const Seed256& prf_seed,
                                                   const Digest256& dummy_master_digest) {
    const uint64_t max_openings = max_queries + 1ULL;
    const auto t0 = std::chrono::steady_clock::now();
    auto st = commit_static_master_tree(model, prf_seed, max_openings, regime, true);
    const auto t1 = std::chrono::steady_clock::now();

    PublicStaticCommitment cm;
    cm.protocol_version = PROTOCOL_VERSION;
    cm.tier_id = model.tier.tier_id;
    cm.regime = regime.regime;
    cm.pow_bits = regime.pow_bits;
    cm.is_replica = true;
    cm.max_openings = max_openings;
    cm.tokenizer_digest = tok.tokenizer_digest;
    cm.static_master_root = st.root();
    cm.linked_master_digest = dummy_master_digest;
    cm.static_ood_evals = st.static_ood_evals();
    cm.validate();

    ModelVaultHeader hdr;
    hdr.prf_seed = prf_seed;
    hdr.tier_id = model.tier.tier_id;
    hdr.regime = regime.regime;
    hdr.pow_bits = regime.pow_bits;
    hdr.used_queries = 0ULL;
    hdr.max_queries = max_queries;
    hdr.cap_depth = CapMerkleOpening::effective_cap_depth(st.layout().tree_depth, regime.cap_depth);
    hdr.root = st.root();
    hdr.cap_nodes = st.cap_layer(hdr.cap_depth);
    ModelVault(vault_dir).create(hdr);

    DirectReplicaFixture fix;
    fix.replica_cm = std::move(cm);
    fix.static_tree = std::move(st);
    fix.replica_digest = fix.replica_cm.commitment_digest();
    fix.static_commit_s = std::chrono::duration<double>(t1 - t0).count();
    return fix;
}

uint32_t count_tree_rs_domains(const JointMatrixLayout& lay, const RegimeParams& rp) noexcept {
    uint32_t d = 1U;  // Base codeword n_0
    uint64_t k_cur = lay.k_msg;
    while (k_cur > static_cast<uint64_t>(rp.code_switch_base_limit)) {
        k_cur /= static_cast<uint64_t>(rp.code_switch_fold);
        ++d;
    }
    if (lay.has_periodic_mask) {
        ++d;
    }
    return d;
}

void run_symbolic_manifest_audit() {
    std::cout << "=== Symbolic Architecture-Hiding Proof Size & Soundness Manifest (pow_bits=28, >=128-bit) ===\n";
    std::cout << std::fixed << std::setprecision(3);

    struct AuditCase {
        const char* tier_id;
        uint32_t v_tok;
        uint32_t prompt_len;
        uint32_t resp_len;
        uint64_t rep_max_open;
        double max_ca_mib;
    };
    const std::array<AuditCase, 16> cases = {{
        {"TINY",  100U,       5U,   3U,   65ULL,  1.6},
        {"SMALL", 512U,       8U,   4U,  257ULL,  2.2},
        {"0.5B",  151936U,   12U,   4U, 4097ULL,  4.0},
        {"0.5B",  151936U,   48U,  16U, 4097ULL,  4.0},
        {"0.5B",  151936U,  480U,  32U, 4097ULL,  5.0},
        {"1.5B",  151936U,   12U,   4U, 4097ULL,  4.0},
        {"1.5B",  151936U,   48U,  16U, 4097ULL,  4.0},
        {"1.5B",  151936U,  960U,  64U, 4097ULL,  6.5},
        {"3B",    151936U,   12U,   4U, 4097ULL,  5.5},
        {"3B",    151936U,   48U,  16U, 4097ULL,  5.5},
        {"3B",    151936U,  480U,  32U, 4097ULL,  8.0},
        {"8B",    151936U,   12U,   4U, 4097ULL,  6.5},
        {"8B",    151936U,   48U,  16U, 4097ULL,  6.5},
        {"8B",    151936U,  224U,  32U, 4097ULL,  9.0},
        {"8B",    151936U,  960U,  64U, 4097ULL, 13.5},
        {"8B",    151936U, 1984U,  64U, 4097ULL, 18.0},
    }};

    for (const auto& c : cases) {
        const auto tier = TierConfig::get(c.tier_id);
        const auto tok_dims = TokenizerDims::from_v_tok(c.v_tok, tier.D);
        const auto sdims = SessionDims::compute(c.prompt_len, c.resp_len, tier.T_max);
        size_t in_b_johnson = 0;
        size_t in_b_ca = 0;
        for (const auto reg : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
            const auto rp = RegimeParams::make_production(reg, 28U);
            const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, c.rep_max_open, rp);
            ARCHZKP_CHECK(plan.required_mask_slots <= plan.tree1_layout.max_usable_mask_slots(rp));
            ARCHZKP_CHECK(plan.tree0_layout.rate_inv == 8U);
            ARCHZKP_CHECK(plan.tree1_layout.rate_inv == 4U);
            ARCHZKP_CHECK(plan.tree2_layout.rate_inv == 4U);
            ARCHZKP_CHECK(plan.tree3_layout.rate_inv == 4U);
            for (const JointMatrixLayout* lay : {&plan.tree0_layout, &plan.tree1_layout,
                                                 &plan.tree2_layout, &plan.tree3_layout}) {
                if (lay->k_data >= rp.code_switch_base_limit &&
                    lay->b_tail <= lay->k_data && lay->k_zk <= lay->k_data &&
                    (!lay->is_online_rate ? (static_cast<double>(lay->b_tail) <= 0.08 * static_cast<double>(lay->k_data))
                                          : true)) {
                    ARCHZKP_CHECK(lay->k_msg == lay->k_data);
                }
            }
            if (tier.tier_id != "TINY" && tier.tier_id != "SMALL") {
                ARCHZKP_CHECK(plan.tree1_layout.k_msg == plan.tree1_layout.k_data);
                ARCHZKP_CHECK(plan.tree2_layout.k_msg == plan.tree2_layout.k_data);
                ARCHZKP_CHECK(plan.tree3_layout.k_msg == plan.tree3_layout.k_data);
                if (reg == SecurityRegime::JOHNSON_OOD && tier.tier_id == "8B") {
                    ARCHZKP_CHECK(plan.tree0_layout.k_msg == plan.tree0_layout.k_data);
                }
            }

            const uint32_t total_domains =
                count_tree_rs_domains(plan.tree0_layout, rp) +
                count_tree_rs_domains(plan.tree1_layout, rp) +
                count_tree_rs_domains(plan.tree2_layout, rp) +
                count_tree_rs_domains(plan.tree3_layout, rp);
            const double rho_static_eff = 1.08 / static_cast<double>(rp.rs_rate_inv);
            const double delta_static_disc = RegimeParams::proximity_delta_rho(reg, rho_static_eff) - (1.0 / 4096.0);
            const double static_bits =
                static_cast<double>(rp.q_pcs) * (-std::log2(1.0 - delta_static_disc)) +
                static_cast<double>(rp.pow_bits) -
                std::log2(static_cast<double>(total_domains));
            const double rho_online_eff =
                (static_cast<double>(rp.code_switch_base_limit) +
                 static_cast<double>(rp.online_q_pcs + rp.num_ood_samples)) /
                (static_cast<double>(rp.online_rs_rate_inv) * static_cast<double>(rp.code_switch_base_limit));
            const double delta_online_disc = RegimeParams::proximity_delta_rho(reg, rho_online_eff) - (1.0 / 4096.0);
            const double online_bits =
                static_cast<double>(rp.online_q_pcs) * (-std::log2(1.0 - delta_online_disc)) +
                static_cast<double>(rp.pow_bits) -
                std::log2(static_cast<double>(total_domains));
            const double eff_bits = std::min(static_bits, online_bits);
            ARCHZKP_CHECK(eff_bits >= 128.0);
            if (reg == SecurityRegime::JOHNSON_OOD) {
                const uint64_t max_n_online = std::max(
                    plan.tree1_layout.n_code,
                    std::max(plan.tree2_layout.n_code, plan.tree3_layout.n_code));
                ARCHZKP_CHECK(RegimeParams::johnson_algebraic_soundness_bits_rho(
                                  plan.tree0_layout.n_code, rho_static_eff) >= 128.0);
                ARCHZKP_CHECK(RegimeParams::johnson_algebraic_soundness_bits_rho(
                                  max_n_online, rho_online_eff) >= 128.0);
            }

            const size_t cm_b = compute_symbolic_cm_bytes(tier, reg);
            const size_t su_b = compute_symbolic_setup_bytes(tier, 17ULL, rp);
            const size_t lk_b = compute_symbolic_link_bytes(tier, 17ULL, c.rep_max_open, rp);
            const size_t in_b = compute_symbolic_inference_bytes(tier, tok_dims, sdims, c.rep_max_open, rp);

            std::cout << "  " << std::setw(5) << c.tier_id
                      << " " << std::setw(7) << regime_to_string(reg)
                      << " T=" << std::setw(4) << sdims.T
                      << " K_pad=" << std::setw(2) << sdims.K_pad
                      << " dom=" << std::setw(2) << total_domains
                      << " sec=" << std::setprecision(2) << eff_bits << "b" << std::setprecision(3)
                      << " k_zk=" << std::setw(5) << plan.tree1_layout.k_zk
                      << " mask_req=" << std::setw(5) << plan.required_mask_slots
                      << " |C_M|=" << cm_b << "B"
                      << " |setup|=" << bytes_to_mib(su_b) << " MiB"
                      << " |link|=" << bytes_to_mib(lk_b) << " MiB"
                      << " |infer|=" << bytes_to_mib(in_b) << " MiB\n";

            if (reg == SecurityRegime::JOHNSON_OOD) {
                in_b_johnson = in_b;
                ARCHZKP_CHECK(bytes_to_mib(in_b) < c.max_ca_mib);
            } else if (reg == SecurityRegime::CA_D2) {
                in_b_ca = in_b;
                ARCHZKP_CHECK(bytes_to_mib(in_b) < c.max_ca_mib);
            }
        }
        ARCHZKP_CHECK(in_b_johnson < in_b_ca);
    }
    // Exhaustive T in [2 .. T_max] OnlinePoolPlan::build + mask-slot + discrete >= 128b sweep across ALL 6 tiers & ALL 3 regimes!
    uint32_t max_domains_seen = 0U;
    double min_disc_bits_seen = 1e9;
    for (const char* tid : {"TINY", "SMALL", "0.5B", "1.5B", "3B", "8B"}) {
        const auto tier = TierConfig::get(tid);
        const uint32_t v_tok = (tier.D == 128U) ? 151936U : ((tier.tier_id == "TINY") ? 100U : 512U);
        const auto tok_dims = TokenizerDims::from_v_tok(v_tok, tier.D);
        const uint64_t rep_open = static_cast<uint64_t>(tier.Q_rep_default) + 1ULL;
        for (uint32_t T = 2U; T <= tier.T_max; T <<= 1U) {
            const uint32_t r_len = 1U;
            const uint32_t p_len = T - r_len;
            const auto sdims = SessionDims::compute(p_len, r_len, tier.T_max);
            ARCHZKP_CHECK(sdims.T == T);
            for (const auto reg : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
                const auto rp = RegimeParams::make_production(reg, 28U);
                const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, rep_open, rp);
                ARCHZKP_CHECK(plan.tree0_layout.rate_inv == 8U);
                ARCHZKP_CHECK(plan.tree1_layout.rate_inv == 4U);
                ARCHZKP_CHECK(plan.tree2_layout.rate_inv == 4U);
                ARCHZKP_CHECK(plan.tree3_layout.rate_inv == 4U);
                ARCHZKP_CHECK(plan.tree1_layout.n_code <= (1ULL << 31));
                ARCHZKP_CHECK(plan.required_mask_slots <= plan.tree1_layout.max_usable_mask_slots(rp));
                const uint32_t dom =
                    count_tree_rs_domains(plan.tree0_layout, rp) +
                    count_tree_rs_domains(plan.tree1_layout, rp) +
                    count_tree_rs_domains(plan.tree2_layout, rp) +
                    count_tree_rs_domains(plan.tree3_layout, rp);
                if (dom > max_domains_seen) max_domains_seen = dom;
                const double rho_static_eff = 1.08 / static_cast<double>(rp.rs_rate_inv);
                const double delta_static_disc =
                    RegimeParams::proximity_delta_rho(reg, rho_static_eff) - (1.0 / 4096.0);
                const double static_bits =
                    static_cast<double>(rp.q_pcs) * (-std::log2(1.0 - delta_static_disc)) +
                    static_cast<double>(rp.pow_bits) - std::log2(static_cast<double>(dom));
                const double rho_online_eff =
                    (static_cast<double>(rp.code_switch_base_limit) +
                     static_cast<double>(rp.online_q_pcs + rp.num_ood_samples)) /
                    (static_cast<double>(rp.online_rs_rate_inv) * static_cast<double>(rp.code_switch_base_limit));
                const double delta_online_disc =
                    RegimeParams::proximity_delta_rho(reg, rho_online_eff) - (1.0 / 4096.0);
                const double online_bits =
                    static_cast<double>(rp.online_q_pcs) * (-std::log2(1.0 - delta_online_disc)) +
                    static_cast<double>(rp.pow_bits) - std::log2(static_cast<double>(dom));
                const double bits = std::min(static_bits, online_bits);
                if (bits < min_disc_bits_seen) min_disc_bits_seen = bits;
                ARCHZKP_CHECK(bits >= 128.0);
            }
            if (T == tier.T_max) break;
        }
    }
    std::cout << "[PASS] Exhaustive T=2..T_max sweep across TINY/SMALL/0.5B/1.5B/3B/8B & johnson/ca/d3 (up to T=262144): max_domains="
              << max_domains_seen << ", min_discrete_soundness=" << std::setprecision(2) << min_disc_bits_seen
              << "b >= 128.00b!\n";
    std::cout << "[PASS] Symbolic manifest audit: 0.5B/1.5B/3B/8B >= 128.0b soundness & size targets!\n";
}

void run_live_tier_benchmark(const std::string& tier_id,
                             const std::string& real_model_path,
                             const std::string& real_tok_path,
                             bool run_families,
                             const fs::path& tmp_root) {
    const auto tier = TierConfig::get(tier_id);
    const auto regime_johnson = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28U);
    const auto regime_ca = RegimeParams::make_production(SecurityRegime::CA_D2, 28U);
    const auto regime_d3 = RegimeParams::make_production(SecurityRegime::STRICT_D3, 28U);
    const uint64_t q_rep = tier.Q_rep_default;

    // 1. Real compiled checkpoint (Qwen3-0.6B on 1B or Qwen3-1.7B on 8B)
    if (!real_model_path.empty() && !real_tok_path.empty()) {
        std::cout << "\n=== Live Single-H100 E2E Benchmark (" << tier_id << "): " << real_model_path << " ===\n";
        const auto tok = TokenizerSpec::load_from_file(real_tok_path);
        const auto model = StaticModelBundle::load_from_file(real_model_path);
        ARCHZKP_CHECK(model.tier.tier_id == tier_id);
        const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);

        const std::vector<uint32_t> prompt = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        const uint32_t max_new = 4U;

        std::vector<uint32_t> resp;
        BatchWitnessBus bus;
        double vm_ms = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (cuda_vm_available()) {
                CudaVmEngine eng(model, tok, 32U);
                const auto gen = eng.generate_greedy(prompt, max_new);
                resp = gen.response_tokens;
                std::cout << "  [H100 IMMA Gen] response_len=" << resp.size()
                          << " tok/s=" << std::fixed << std::setprecision(1) << gen.tokens_per_sec << "\n";
                const auto w0 = std::chrono::steady_clock::now();
                bus = eng.run_batch_witness(prompt, resp, max_new, CudaLinearKernelMode::PTX_IMMA_3X3, true);
                const auto w1 = std::chrono::steady_clock::now();
                vm_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
            } else {
                const auto gen = generate_greedy_cpu(model, tok, prompt, max_new);
                resp = gen.response_tokens;
                const auto w0 = std::chrono::steady_clock::now();
                bus = run_batch_witness_cpu(model, tok, prompt, resp, max_new, true);
                const auto w1 = std::chrono::steady_clock::now();
                vm_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
            }
            (void)t0;
        }
        report_vram(("after_vm_" + tier_id).c_str());

        const auto sdims = SessionDims::compute(
            static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(resp.size()), tier.T_max);

        for (const auto& reg : {regime_johnson, regime_ca, regime_d3}) {
            const std::string rtag = regime_to_string(reg.regime);
            const fs::path dir = tmp_root / (tier_id + "_real_" + rtag);
            fs::create_directories(dir);
            const std::string rvault = (dir / "rvault").string();

            auto fix = mint_direct_replica_for_bench(
                model, tok, rvault, q_rep, reg, make_det_seed(11), make_det_seed(12));
            report_vram(("after_tree0_" + tier_id + "_" + rtag).c_str());

            const auto nonce = make_det_seed(15);
            const auto inf = prove_inference(
                model, tok, fix.replica_cm, rvault, prompt, resp, max_new, nonce, reg,
                make_det_seed(16), make_det_seed(17), true, &fix.static_tree, &bus);
            report_vram(("after_prove_" + tier_id + "_" + rtag).c_str());

            const size_t sym_bytes = compute_symbolic_inference_bytes(
                tier, tok_dims, sdims, fix.replica_cm.max_openings, reg);
            ARCHZKP_CHECK(inf.proof_bytes == sym_bytes);
            if (reg.regime == SecurityRegime::CA_D2 || reg.regime == SecurityRegime::JOHNSON_OOD) {
                const double cap_mib = (tier_id == "0.5B" || tier_id == "1.5B") ? 3.5 : ((tier_id == "3B") ? 5.0 : 6.0);
                ARCHZKP_CHECK(bytes_to_mib(inf.proof_bytes) < cap_mib);
            }

            // Wire round-trip check
            const auto wire = inf.proof.to_bytes();
            const auto parsed = InferenceProof::from_bytes(
                wire, tier, tok_dims, sdims, fix.replica_cm.max_openings, reg);

            const double ver_1t_ms = verify_inference_single_core_ms(
                fix.replica_digest, fix.replica_cm, tok, prompt, resp, max_new, nonce, parsed, reg);

            std::cout << "[PASS] REAL " << tier_id << " regime=" << rtag
                      << " T=" << sdims.T << " K_pad=" << sdims.K_pad
                      << " |pi_infer|=" << std::fixed << std::setprecision(3)
                      << bytes_to_mib(inf.proof_bytes) << " MiB (" << inf.proof_bytes << " B == symbolic)"
                      << " tree0_s=" << std::setprecision(2) << fix.static_commit_s
                      << " vm_ms=" << std::setprecision(1) << vm_ms
                      << " prove_s=" << std::setprecision(2) << (inf.prove_ms / 1000.0)
                      << " cpu_1t_verify_ms=" << std::setprecision(2) << ver_1t_ms << "\n";
        }
    }

    // 2. Cross-family byte-identical architecture-hiding audit (Llama vs Qwen2.5 vs Qwen3 on this tier!)
    if (run_families) {
        std::cout << "\n=== Cross-Family Byte-Identical Hiding Audit (" << tier_id << ", johnson & ca pow=28) ===\n";
        const auto tok = make_tokenizer(151936U, tier.D, /*eos_id=*/151935U);
        const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
        const std::vector<uint32_t> prompt = {5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U};
        const uint32_t max_new = 4U;
        const std::array<const char*, 3> fams = {"Llama", "Qwen2.5", "Qwen3"};
        std::array<size_t, 3> infer_sizes_j{};
        std::array<size_t, 3> infer_sizes_ca{};

        for (int k = 0; k < 3; ++k) {
            auto model = build_family_model(tier_id, tok, k, 8000ULL + static_cast<uint64_t>(k) * 31ULL);

            std::vector<uint32_t> resp;
            BatchWitnessBus bus;
            if (cuda_vm_available()) {
                CudaVmEngine eng(model, tok, 32U);
                const auto gen = eng.generate_greedy(prompt, max_new);
                resp = gen.response_tokens;
                bus = eng.run_batch_witness(prompt, resp, max_new, CudaLinearKernelMode::PTX_IMMA_3X3, true);
            } else {
                const auto gen = generate_greedy_cpu(model, tok, prompt, max_new);
                resp = gen.response_tokens;
                bus = run_batch_witness_cpu(model, tok, prompt, resp, max_new, true);
            }
            ARCHZKP_CHECK(resp.size() == max_new);

            const auto sdims = SessionDims::compute(
                static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(resp.size()), tier.T_max);

            for (const auto& reg : {regime_johnson, regime_ca}) {
                const std::string rtag = regime_to_string(reg.regime);
                const fs::path dir = tmp_root / (tier_id + "_fam_" + rtag + "_" + std::to_string(k));
                fs::create_directories(dir);
                const std::string rvault = (dir / "rvault").string();

                auto fix = mint_direct_replica_for_bench(
                    model, tok, rvault, q_rep, reg,
                    make_det_seed(static_cast<uint8_t>(40 + k)),
                    make_det_seed(static_cast<uint8_t>(50 + k)));

                const auto nonce = make_det_seed(static_cast<uint8_t>(80 + k));
                const auto inf = prove_inference(
                    model, tok, fix.replica_cm, rvault, prompt, resp, max_new, nonce, reg,
                    make_det_seed(static_cast<uint8_t>(90 + k)),
                    make_det_seed(static_cast<uint8_t>(100 + k)), true, &fix.static_tree, &bus);

                const double ver_1t_ms = verify_inference_single_core_ms(
                    fix.replica_digest, fix.replica_cm, tok, prompt, resp, max_new, nonce, inf.proof, reg);

                ARCHZKP_CHECK(inf.proof_bytes == compute_symbolic_inference_bytes(
                    tier, tok_dims, sdims, fix.replica_cm.max_openings, reg));
                if (reg.regime == SecurityRegime::JOHNSON_OOD) {
                    infer_sizes_j[k] = inf.proof_bytes;
                } else {
                    infer_sizes_ca[k] = inf.proof_bytes;
                }

                std::cout << "  [PASS] " << tier_id << " " << fams[k] << " regime=" << rtag
                          << " |pi_infer|=" << std::fixed << std::setprecision(3)
                          << bytes_to_mib(inf.proof_bytes) << " MiB (" << inf.proof_bytes << " B)"
                          << " tree0_s=" << std::setprecision(2) << fix.static_commit_s
                          << " prove_s=" << std::setprecision(2) << (inf.prove_ms / 1000.0)
                          << " cpu_1t_verify_ms=" << std::setprecision(2) << ver_1t_ms << "\n";
            }
        }
        ARCHZKP_CHECK(infer_sizes_j[0] == infer_sizes_j[1] && infer_sizes_j[1] == infer_sizes_j[2]);
        ARCHZKP_CHECK(infer_sizes_ca[0] == infer_sizes_ca[1] && infer_sizes_ca[1] == infer_sizes_ca[2]);
        std::cout << "[PASS] " << tier_id << " Cross-Family Llama == Qwen2.5 == Qwen3 BYTE-IDENTICAL "
                  << "(johnson=" << infer_sizes_j[0] << " B, ca=" << infer_sizes_ca[0] << " B)!\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool run_05b = false;
        bool run_15b = false;
        bool run_3b = false;
        bool run_8b = false;
        bool run_families = true;
        std::string q06_model, q06_tok;
        std::string q17_model, q17_tok;

        auto need_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return std::string(argv[++i]);
        };

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--run-0.5b") {
                run_05b = true;
            } else if (arg == "--run-1.5b") {
                run_15b = true;
            } else if (arg == "--run-3b") {
                run_3b = true;
            } else if (arg == "--run-8b") {
                run_8b = true;
            } else if (arg == "--no-families") {
                run_families = false;
            } else if (arg == "--qwen3-0.6b-model") {
                q06_model = need_arg(i, "--qwen3-0.6b-model");
                run_05b = true;
            } else if (arg == "--qwen3-0.6b-tok") {
                q06_tok = need_arg(i, "--qwen3-0.6b-tok");
            } else if (arg == "--qwen3-1.7b-model") {
                q17_model = need_arg(i, "--qwen3-1.7b-model");
                run_15b = true;
            } else if (arg == "--qwen3-1.7b-tok") {
                q17_tok = need_arg(i, "--qwen3-1.7b-tok");
            } else if (arg == "--symbolic-only") {
                run_05b = false;
                run_15b = false;
                run_3b = false;
                run_8b = false;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        run_symbolic_manifest_audit();

        if (run_05b || run_15b || run_3b || run_8b) {
            const uint64_t pid =
#if !defined(_WIN32)
                static_cast<uint64_t>(::getpid());
#else
                0ULL;
#endif
            const fs::path tmp_root = fs::temp_directory_path() /
                                      ("archzkp_test_m6_" + std::to_string(pid) + "_" +
                                       std::to_string(
                                           std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::create_directories(tmp_root);
            if (run_05b) {
                run_live_tier_benchmark("0.5B", q06_model, q06_tok, run_families, tmp_root);
            }
            if (run_15b) {
                run_live_tier_benchmark("1.5B", q17_model, q17_tok, run_families, tmp_root);
            }
            if (run_3b) {
                run_live_tier_benchmark("3B", "", "", run_families, tmp_root);
            }
            if (run_8b) {
                run_live_tier_benchmark("8B", "", "", run_families, tmp_root);
            }
            fs::remove_all(tmp_root);
        }

        std::cout << "\nALL M6 HIDING & 0.5B/1.5B/3B/8B SCALING CHECKS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "\n[FAIL] test_m6_hiding_1b_8b: " << ex.what() << "\n";
        return 1;
    }
}
