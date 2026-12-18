#include "archzkp/pools/setup_link.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
namespace archzkp::cuda {
bool cuda_eval_setup_weight_limbs(std::span<const uint8_t> packed, const void* resident,
                                 std::span<const ExtField> eq_lo, std::span<const ExtField> eq_mid,
                                 std::span<const ExtField> eq_hi, std::array<ExtField, 3>& evals);
}
#endif

namespace {

using namespace archzkp;
namespace fs = std::filesystem;

Seed256 make_det_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 53U + i * 29U + 11U) & 0xFFU);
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

TokenizerSpec make_tokenizer(uint32_t v_tok, uint32_t D) {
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
    tok.is_eos[1] = 1U;
    tok.tokenizer_digest = compute_tokenizer_digest(tok);
    return tok;
}

// Self-contained builder for genuinely heterogeneous Transformer models on TINY or SMALL:
//   arch_kind == 0: Mini-Llama (1 layer, no bias, standard RoPE, global attn)
//   arch_kind == 1: Mini-Qwen2 (1 layer, QKV+MLP biases, SWA sliding window W_swa = 8)
//   arch_kind == 2: Mini-Qwen3 (2 layers, QK-Norm RMSNorm groups, different drawer count & occupancy)
StaticModelBundle build_heterogeneous_model(const std::string& tier_id,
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

    // Reserve group 0 as idle group so all idle norm slots default safely to grp_id = 0!
    uint32_t next_drawer = 1U;
    uint32_t next_w = 1U;
    uint32_t next_emb = 0U;
    uint32_t next_mm = 0U;
    uint32_t next_lin = 0U;
    uint32_t next_norm = 0U;
    uint32_t next_grp = 1U;  // Group 0 stays idle!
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
            for (uint32_t b = 0; b < tok.B_tok; ++b) set_w_tile(m, base_w + b, rng, 256);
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
        const uint32_t pivot = dsts.front();
        m.b_grp[g] = 1U;
        m.pivot_norm[g] = pivot;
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
                m.gamma[static_cast<size_t>(u) * D + c] = 4096 + static_cast<int32_t>((rng() % 257) - 128);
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
                    m.beta[static_cast<size_t>(u) * D + c] = static_cast<int32_t>((rng() % 1025) - 512);
                }
            }
            for (uint32_t s : srcs) {
                const uint32_t i = next_mm++;
                const uint32_t w = next_w++;
                ARCHZKP_CHECK(w < tier.R_cap);
                set_w_tile(m, w, rng, 512);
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

    const uint32_t n_hidden = (arch_kind == 2) ? 2U : 2U;
    const uint32_t n_layers = (arch_kind == 2) ? 2U : 1U;
    const bool use_bias = (arch_kind == 1);
    const bool use_qk_norm = (arch_kind == 2);
    const uint32_t swa_win = (arch_kind == 1) ? 8U : tier.T_max;

    auto cur = add_emb(n_hidden);

    for (uint32_t layer = 0; layer < n_layers; ++layer) {
        auto normed = add_rmsnorm(cur);
        // GQA: 2 Q heads, 1 K head, 1 V head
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

    m.validate(tok);
    return m;
}

class TempDirGuard {
public:
    explicit TempDirGuard(const std::string& tag) {
        const uint64_t pid =
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid());
#else
            0ULL;
#endif
        const uint64_t ts = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto base = fs::temp_directory_path() /
                          ("archzkp_m4_" + tag + "_" + std::to_string(pid) + "_" +
                           std::to_string(ts) + "_" + std::to_string(counter_++));
        fs::remove_all(base);
        fs::create_directories(base);
        path_ = base;
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    std::string sub(const std::string& name) const {
        return (path_ / name).string();
    }

private:
    fs::path path_;
    static inline uint64_t counter_ = 1;
};

void check_published_static_cache(const fs::path& vault) {
    ARCHZKP_CHECK(fs::is_regular_file(vault / "static_merkle.cache"));
    for (const auto& entry : fs::directory_iterator(vault)) {
        ARCHZKP_CHECK(!entry.path().filename().string().starts_with("static_merkle.cache.tmp."));
    }
}

void corrupt_small_cache_leaves(const fs::path& cache, size_t n_code) {
    ARCHZKP_CHECK(n_code < (1ULL << 20));  // Full format ends with the contiguous leaf slab.
    const std::vector<char> zero_leaves(n_code * sizeof(Digest256));
    const auto offset = fs::file_size(cache) - zero_leaves.size();
    std::fstream out(cache, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(static_cast<std::streamoff>(offset));
    out.write(zero_leaves.data(), static_cast<std::streamsize>(zero_leaves.size()));
    out.close();
    ARCHZKP_CHECK(out.good());
}

void test_checked_static_cache_reads(uint32_t table_width) {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    const std::array regs{TableRegistration::make("cache_fixture", {table_width})};
    const auto b_tail = reg.static_blinding_tail_for_openings(1);
    const auto layout = JointMatrixLayout::build(0, false, regs, table_width, b_tail, reg, false, 0, true);
    auto data = std::make_shared<std::vector<Fp>>(layout.m_rows * layout.k_data, Fp(37));
    const auto source = std::make_shared<const CompactFpRowSource>(layout.m_rows, layout.k_data,
        std::vector<CompactFpRowSource::Segment>{{0, data->size(), CompactFpRowSource::Codec::FP64,
            {reinterpret_cast<const uint8_t*>(data->data()), data->size() * sizeof(Fp)}}},
        std::vector<std::shared_ptr<const void>>{data});
    const auto tree = JointMasterTree::commit_fp_compact(layout, make_det_seed(8), source, false);
    ModelVaultHeader header;
    header.prf_seed = tree.prf_seed();
    header.root = tree.root();
    header.tier_id = "TINY";
    header.regime = reg.regime;
    header.pow_bits = reg.pow_bits;
    header.max_queries = 1;
    header.cap_depth = CapMerkleOpening::effective_cap_depth(layout.tree_depth, reg.cap_depth);
    header.cap_nodes = tree.cap_layer(header.cap_depth);
    const auto digest = [] { return make_det_seed(9); };
    const std::array<uint64_t, 4> cols{123, layout.n_code - 1, 124, layout.n_code / 2};
    CapMerkleOpening expect_opening;
    std::vector<Fp> expect_cols;
    std::vector<ExtField> ext, mask;
    tree.open_columns(cols, reg.cap_depth, expect_opening, expect_cols, ext, mask, 0);

    TempDirGuard tmp("pread");
    const auto vault = tmp.sub("vault");
    fs::create_directory(vault);
    const auto file = fs::path(vault) / "static_merkle.cache";
    const size_t tile_count = layout.n_code / detail::HostMerkleTiles::kTileLeaves;
    const bool tiled = layout.n_code >= (1ULL << 20) && tile_count >= header.cap_nodes.size();
    const size_t trailing_upper_bytes = tiled ? 2 * tile_count * sizeof(Digest256) : 0;
    auto load = [&] {
        auto cached = JointMasterTree::load_static_merkle_cache(
            vault, header, false, layout, tree.root(), tree.static_ood_evals(), source, digest, false);
        ARCHZKP_CHECK(cached && cached->tree_nodes().empty());
        return std::move(*cached);
    };
    const auto check_opening = [&](const JointMasterTree& cached) {
        CapMerkleOpening opening;
        std::vector<Fp> fp_cols;
        cached.open_columns(cols, reg.cap_depth, opening, fp_cols, ext, mask, 0);
        ARCHZKP_CHECK(fp_cols == expect_cols && opening.cap_nodes == expect_opening.cap_nodes &&
                      opening.col_salts == expect_opening.col_salts &&
                      opening.sibling_hashes == expect_opening.sibling_hashes);
    };

    ARCHZKP_CHECK(tree.save_static_merkle_cache(vault, header, false, digest));
    const auto full_cap = tree.cap_layer(layout.tree_depth);
    {
        auto cached = load();
        check_opening(cached);
        // Truncate the open descriptor's file before its next tile read.
        fs::resize_file(file, fs::file_size(file) - trailing_upper_bytes - 1);
        check_opening(cached);
        (*data)[0] += Fp::one();
        ARCHZKP_CHECK(cached.cap_layer(layout.tree_depth) == full_cap);  // Reuse the authenticated repair.
        (*data)[0] -= Fp::one();
    }

    ARCHZKP_CHECK(tree.save_static_merkle_cache(vault, header, false, digest));
    {
        const auto leaves_offset = fs::file_size(file) - trailing_upper_bytes - layout.n_code * sizeof(Digest256);
        std::fstream out(file, std::ios::in | std::ios::out | std::ios::binary);
        const Digest256 invalid{};
        out.seekp(static_cast<std::streamoff>(leaves_offset + cols[0] * sizeof(Digest256)));
        out.write(reinterpret_cast<const char*>(invalid.data()), invalid.size());
        out.close();
        ARCHZKP_CHECK(out.good());
    }
    const auto corrupted = load();  // The header and upper slab still authenticate.
    check_opening(corrupted);
    ARCHZKP_CHECK(corrupted.cap_layer(layout.tree_depth) == full_cap);
    std::cout << "[PASS] Checked " << (tiled ? "tiled" : "full")
              << " static cache reads and reuse after truncation or corrupt leaves\n";
}

void test_fused_weight_validation_and_owner(const StaticModelBundle& good_model, const TokenizerSpec& tok) {
    auto boundary_model = good_model;
    constexpr size_t shard_bytes = detail::kStaticWeightDigestShardBytes;
    constexpr size_t straddling_word = (shard_bytes / 3) * 3;
    static_assert(straddling_word < shard_bytes && straddling_word + 2 == shard_bytes);
    boundary_model.tier.R_cap = 4096;
    boundary_model.W_packed.resize(size_t(boundary_model.tier.R_cap) * tok.D * tok.D * 3);
    pack_int20(-524288, boundary_model.W_packed.data() + straddling_word);
    pack_int20(524287, boundary_model.W_packed.data() + straddling_word + 3);

    boundary_model.validate(tok);
    const auto weights = boundary_model.w_packed_span();
    const std::array<uint8_t, 3> min_encoding{0x00, 0x00, 0xf8};
    ARCHZKP_CHECK(std::equal(min_encoding.begin(), min_encoding.end(), weights.begin() + straddling_word));
    std::vector<Digest256> legacy_shards;
    for (size_t pos = 0; pos < weights.size(); pos += shard_bytes) {
        legacy_shards.push_back(blake3_256(weights.subspan(pos, std::min(shard_bytes, weights.size() - pos))));
    }
    const auto expected = detail::canonical_static_model_digest_from_weight_shards(boundary_model, legacy_shards);
    ARCHZKP_CHECK(boundary_model.validate_and_compute_static_digest(tok) == expected);
    ARCHZKP_CHECK(boundary_model.has_canonical_static_digest && boundary_model.cached_canonical_static_digest == expected);

    const auto owner = boundary_model.w_packed_lifetime_owner();
    const auto* retained = static_cast<const uint8_t*>(owner.get());
#if defined(ARCHZKP_CUDA_ENABLED)
    const bool check_gpu = is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (256ULL << 20);
    const std::array eq{ExtField::one()};
    if (check_gpu) {
        std::array<ExtField, 3> evals;
        ARCHZKP_CHECK(cuda::cuda_eval_setup_weight_limbs(min_encoding, nullptr, eq, eq, eq, evals));
        ARCHZKP_CHECK((evals == std::array{ExtField(Fp::from_signed(-524288)), ExtField::zero(), ExtField::zero()}));
    }
#endif
    for (const auto& bad_word : {std::array<uint8_t, 3>{0xff, 0xff, 0xf7},
                                 std::array<uint8_t, 3>{0x00, 0x00, 0x08}}) {
        std::copy(bad_word.begin(), bad_word.end(), boundary_model.W_packed.begin() + straddling_word);
        ARCHZKP_CHECK(expect_throws([&] { (void)boundary_model.validate_and_compute_static_digest(tok); }));
        ARCHZKP_CHECK(!boundary_model.has_canonical_static_digest);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (check_gpu) {
            std::array<ExtField, 3> evals;
            ARCHZKP_CHECK(!cuda::cuda_eval_setup_weight_limbs(bad_word, nullptr, eq, eq, eq, evals));
        }
#endif
    }
    boundary_model.release_w_packed();
    ARCHZKP_CHECK(boundary_model.w_packed_empty() && !boundary_model.w_packed_lifetime_owner());
    ARCHZKP_CHECK(unpack_i24_3bytes(retained + straddling_word) == -524288);
    ARCHZKP_CHECK(unpack_i24_3bytes(retained + straddling_word + 3) == 524287);

    auto model = good_model;
    const auto original = model.w_at(1, 0, 0);
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    const auto tree = commit_static_master_tree(model, make_det_seed(10), 2, reg, false);
    model.release_w_packed();
    std::array<Fp, 1> value;
    tree.read_table_fp_range(ST_W, size_t(tok.D) * tok.D, value);
    ARCHZKP_CHECK(value[0] == Fp::from_signed(original));

#if defined(__linux__)
    auto mapped_model = good_model;
    auto backing = std::make_shared<StaticModelBundle::WPackedMmapBacking>();
    backing->map_len = mapped_model.w_packed_bytes();
    void* map = ::mmap(nullptr, backing->map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ARCHZKP_CHECK(map != MAP_FAILED);
    backing->map_base = map;
    backing->data_ptr = static_cast<const uint8_t*>(map);
    backing->data_len = backing->map_len;
    std::memcpy(map, mapped_model.W_packed.data(), backing->map_len);
    ARCHZKP_CHECK(::mprotect(map, backing->map_len, PROT_READ) == 0);
    mapped_model.release_w_packed();
    mapped_model.w_packed_mmap_ = std::move(backing);
    const auto mapped_owner = mapped_model.w_packed_lifetime_owner();
    ARCHZKP_CHECK(mapped_owner.get() == mapped_model.w_packed_span().data());
    mapped_model.release_w_packed();
    ARCHZKP_CHECK(unpack_i24_3bytes(static_cast<const uint8_t*>(mapped_owner.get()) + 3 * tok.D * tok.D) == original);
#endif
    std::cout << "[PASS] Fused int20 and digest validation across shards, and packed-weight lifetime\n";
}

void test_tokenizer_and_commitment_wire() {
    const auto tok = make_tokenizer(32U, 16U);
    const auto tier = TierConfig::get("TINY");
    authenticate_tokenizer_spec(tok, tier);

    // Tampered valid_vocab bit must fail digest check
    {
        auto bad = tok;
        bad.valid_vocab[5] = 0U;
        ARCHZKP_CHECK(expect_throws([&]() { authenticate_tokenizer_spec(bad, tier); }));
    }
    // Tampered digest must fail
    {
        auto bad = tok;
        bad.tokenizer_digest[0] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() { authenticate_tokenizer_spec(bad, tier); }));
    }

    PublicStaticCommitment cm;
    cm.protocol_version = PROTOCOL_VERSION;
    cm.tier_id = "TINY";
    cm.regime = SecurityRegime::CA_D2;
    cm.pow_bits = 8U;
    cm.is_replica = false;
    cm.max_openings = 5ULL;
    cm.tokenizer_digest = tok.tokenizer_digest;
    cm.static_master_root = make_det_seed(7);
    cm.linked_master_digest = Digest256{};

    BinaryWriter w;
    cm.serialize(w);
    BinaryReader r(w.data());
    const auto parsed = PublicStaticCommitment::deserialize(r);
    ARCHZKP_CHECK(r.eof());
    ARCHZKP_CHECK(parsed.commitment_digest() == cm.commitment_digest());

    // V3 BLAKE3-256 commitment_digest & JOHNSON_OOD wire round-trip
    ARCHZKP_CHECK(std::string_view(PROTOCOL_VERSION) == "ARCHZKP-PROD-V3");
    {
        Blake3State bh;
        bh.init();
        const std::string_view dom(DOMAIN_CM_DIGEST);
        bh.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(dom.data()), dom.size()));
        bh.update_u64_le(dom.size());
        bh.update_u64_le(cm.protocol_version.size());
        bh.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(cm.protocol_version.data()), cm.protocol_version.size()));
        bh.update_u64_le(cm.tier_id.size());
        bh.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(cm.tier_id.data()), cm.tier_id.size()));
        bh.update_u8(static_cast<uint8_t>(cm.regime));
        bh.update_u32_le(cm.pow_bits);
        bh.update_u8(cm.is_replica ? 1U : 0U);
        bh.update_u64_le(cm.max_openings);
        bh.update(cm.tokenizer_digest);
        bh.update(cm.static_master_root);
        bh.update(cm.linked_master_digest);
        bh.update_u64_le(cm.static_ood_evals.size());
        for (const auto& e : cm.static_ood_evals) {
            bh.update_u64_le(e.c0.v);
            bh.update_u64_le(e.c1.v);
            bh.update_u64_le(e.c2.v);
        }
        ARCHZKP_CHECK(cm.commitment_digest() == bh.finalize_256());
        ARCHZKP_CHECK(w.size() == PublicStaticCommitment::exact_wire_bytes(tier, SecurityRegime::CA_D2));

        // JOHNSON_OOD requires exact static_master_m_rows(tier) static_ood_evals!
        const size_t n_sood = static_cast<size_t>(static_master_m_rows(tier));
        auto cm_j = cm;
        cm_j.regime = SecurityRegime::JOHNSON_OOD;
        // Empty static_ood_evals on JOHNSON_OOD must be rejected
        ARCHZKP_CHECK(expect_throws([&]() { cm_j.validate(); }));
        cm_j.static_ood_evals.resize(n_sood);
        for (size_t i = 0; i < n_sood; ++i) {
            cm_j.static_ood_evals[i] = ExtField(
                Fp::from_raw_unchecked(100ULL + i),
                Fp::from_raw_unchecked(200ULL + i),
                Fp::from_raw_unchecked(300ULL + i));
        }
        BinaryWriter wj;
        cm_j.serialize(wj);
        ARCHZKP_CHECK(wj.size() == PublicStaticCommitment::exact_wire_bytes(tier, SecurityRegime::JOHNSON_OOD));
        BinaryReader rj(wj.data());
        const auto parsed_j = PublicStaticCommitment::deserialize(rj);
        ARCHZKP_CHECK(rj.eof());
        ARCHZKP_CHECK(parsed_j.regime == SecurityRegime::JOHNSON_OOD);
        ARCHZKP_CHECK(parsed_j.static_ood_evals == cm_j.static_ood_evals);
        ARCHZKP_CHECK(parsed_j.commitment_digest() == cm_j.commitment_digest());
        ARCHZKP_CHECK(parsed_j.commitment_digest() != cm.commitment_digest());

        // Changing 1 limb of static_ood_evals must change commitment_digest()
        auto cm_j2 = cm_j;
        cm_j2.static_ood_evals[0] += ExtField::one();
        ARCHZKP_CHECK(cm_j2.commitment_digest() != cm_j.commitment_digest());

        // Non-empty static_ood_evals on CA_D2 must be rejected
        auto bad_ca_sood = cm;
        bad_ca_sood.static_ood_evals.push_back(ExtField::one());
        ARCHZKP_CHECK(expect_throws([&]() { bad_ca_sood.validate(); }));
    }

    // Master commitment with non-zero linked_master_digest must be rejected
    {
        auto bad = cm;
        bad.linked_master_digest[0] = 1U;
        ARCHZKP_CHECK(expect_throws([&]() { bad.validate(); }));
    }
    // Replica commitment with all-zero linked_master_digest must be rejected
    {
        auto bad = cm;
        bad.is_replica = true;
        ARCHZKP_CHECK(expect_throws([&]() { bad.validate(); }));
    }
    // L-2: Replica commitment with max_openings < 2 must be rejected in validate()
    {
        auto bad = cm;
        bad.is_replica = true;
        bad.max_openings = 1ULL;
        bad.linked_master_digest = cm.commitment_digest();
        ARCHZKP_CHECK(expect_throws([&]() { bad.validate(); }));
    }

    std::cout << "[PASS] Test 1: Tokenizer digest authentication & PublicStaticCommitment wire validation\n";
}

void test_heterogeneous_tiny_hiding_and_link(const RegimeParams& regime,
                                             const std::string& label,
                                             const std::vector<std::pair<std::string, StaticModelBundle>>& models,
                                             const TokenizerSpec& tok,
                                             bool prefer_cuda) {
    TempDirGuard tmp("hetero_" + label);
    size_t ref_cm0_bytes = 0;
    size_t ref_su_bytes = 0;
    size_t ref_cmj_bytes = 0;
    size_t ref_lk_bytes = 0;

    const auto tier = TierConfig::get(models[0].second.tier.tier_id);
    const uint64_t max_links = 4ULL;
    const uint64_t rep_queries = 8ULL;

    for (size_t idx = 0; idx < models.size(); ++idx) {
        const auto& [mname, model] = models[idx];
        const std::string mv_dir = tmp.sub("master_vault_" + std::to_string(idx));
        const std::string rv_dir = tmp.sub("replica_vault_" + std::to_string(idx));

        const auto t0 = std::chrono::steady_clock::now();
        const auto su_res = prove_setup(
            model, tok, mv_dir, max_links, regime,
            make_det_seed(static_cast<uint8_t>(10 + idx)),
            make_det_seed(static_cast<uint8_t>(20 + idx)),
            prefer_cuda);
        const auto t1 = std::chrono::steady_clock::now();

        BinaryWriter cm0_w, su_w;
        su_res.master_cm.serialize(cm0_w);
        su_res.proof.serialize(su_w);
        ARCHZKP_CHECK(su_w.size() == SetupProof::exact_wire_bytes(tier, su_res.master_cm.max_openings, regime));

        BinaryReader cm0_r(cm0_w.data()), su_r(su_w.data());
        const auto parsed_cm0 = PublicStaticCommitment::deserialize(cm0_r);
        const auto parsed_su = SetupProof::deserialize(su_r, tier, parsed_cm0.max_openings, regime);
        ARCHZKP_CHECK(cm0_r.eof() && su_r.eof());

        const auto v0 = std::chrono::steady_clock::now();
        const auto verified_master_dig = verify_setup(parsed_cm0, tok, parsed_su, regime);
        const auto v1 = std::chrono::steady_clock::now();
        ARCHZKP_CHECK(verified_master_dig == su_res.master_digest);

        const auto l0 = std::chrono::steady_clock::now();
        const auto lk_res = prove_replica_link(
            model, parsed_cm0, mv_dir, rv_dir, rep_queries, regime,
            make_det_seed(static_cast<uint8_t>(30 + idx)),
            make_det_seed(static_cast<uint8_t>(40 + idx)),
            prefer_cuda);
        const auto l1 = std::chrono::steady_clock::now();

        ARCHZKP_CHECK(lk_res.master_link_index == 0ULL);
        ARCHZKP_CHECK(lk_res.replica_cm.is_replica);
        ARCHZKP_CHECK(lk_res.replica_cm.linked_master_digest == verified_master_dig);
        ARCHZKP_CHECK(lk_res.replica_cm.static_master_root != parsed_cm0.static_master_root);

        BinaryWriter cmj_w, lk_w;
        lk_res.replica_cm.serialize(cmj_w);
        lk_res.proof.serialize(lk_w);
        ARCHZKP_CHECK(lk_w.size() == ReplicaLinkProof::exact_wire_bytes(
                                         tier, parsed_cm0.max_openings, lk_res.replica_cm.max_openings, regime));

        BinaryReader cmj_r(cmj_w.data()), lk_r(lk_w.data());
        const auto parsed_cmj = PublicStaticCommitment::deserialize(cmj_r);
        const auto parsed_lk = ReplicaLinkProof::deserialize(
            lk_r, tier, parsed_cm0.max_openings, parsed_cmj.max_openings, regime);
        ARCHZKP_CHECK(cmj_r.eof() && lk_r.eof());

        const auto lv0 = std::chrono::steady_clock::now();
        const auto verified_rep_dig = verify_replica_link(
            verified_master_dig, parsed_cm0, parsed_cmj, parsed_lk, regime);
        const auto lv1 = std::chrono::steady_clock::now();
        ARCHZKP_CHECK(verified_rep_dig == lk_res.replica_digest);

        if (idx == 0) {
            ref_cm0_bytes = cm0_w.size();
            ref_su_bytes = su_w.size();
            ref_cmj_bytes = cmj_w.size();
            ref_lk_bytes = lk_w.size();
        } else {
            // Non-negotiable architecture-hiding invariant: 100% byte-identical wire sizes!
            ARCHZKP_CHECK(cm0_w.size() == ref_cm0_bytes);
            ARCHZKP_CHECK(su_w.size() == ref_su_bytes);
            ARCHZKP_CHECK(cmj_w.size() == ref_cmj_bytes);
            ARCHZKP_CHECK(lk_w.size() == ref_lk_bytes);
        }

        const double su_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double suv_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
        const double lk_ms = std::chrono::duration<double, std::milli>(l1 - l0).count();
        const double lkv_ms = std::chrono::duration<double, std::milli>(lv1 - lv0).count();
        std::cout << "  [" << label << " / " << mname << "] "
                  << "|C_M0|=" << cm0_w.size() << "B |pi_setup|=" << su_w.size() << "B "
                  << "|C_Mj|=" << cmj_w.size() << "B |pi_link|=" << lk_w.size() << "B "
                  << "(setup=" << std::fixed << std::setprecision(1) << su_ms << "ms, v_su=" << suv_ms
                  << "ms, link=" << lk_ms << "ms, v_lk=" << lkv_ms << "ms)\n";
    }

    std::cout << "[PASS] Positive setup -> verify_setup -> link -> verify_replica_link (" << label
              << ", " << models.size() << " models, 100% byte-identical wire sizes)\n";
}

void test_negative_setup_and_tamper_rejection(const StaticModelBundle& good_model,
                                              const TokenizerSpec& tok,
                                              bool prefer_cuda) {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    TempDirGuard tmp("neg_setup");

    // 1. Cyclic DAG (src >= dst): set an active micro-op src_X[i] = dst_lin[acc_slot[i]]
    {
        auto bad = good_model;
        bool mutated = false;
        for (uint32_t i = 0; i < bad.tier.I_mm; ++i) {
            if (bad.is_real_mm[i] == 1U) {
                bad.src_X[i] = bad.dst_lin[bad.acc_slot[i]];
                mutated = true;
                break;
            }
        }
        ARCHZKP_CHECK(mutated);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_setup(bad, tok, tmp.sub("cyc"), 2, reg, make_det_seed(51), make_det_seed(52), prefer_cuda);
        }));
    }

    // 2. Duplicate SSA drawer writer: make two active linear slots write the exact same dst_lin
    {
        auto bad = good_model;
        uint32_t first_lin = UINT32_MAX;
        uint32_t second_lin = UINT32_MAX;
        for (uint32_t u = 0; u < bad.tier.N_lin; ++u) {
            if (bad.is_real_lin[u] == 1U) {
                if (first_lin == UINT32_MAX) first_lin = u;
                else { second_lin = u; break; }
            }
        }
        ARCHZKP_CHECK(first_lin != UINT32_MAX && second_lin != UINT32_MAX);
        bad.dst_lin[second_lin] = bad.dst_lin[first_lin];
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_setup(bad, tok, tmp.sub("ssa"), 2, reg, make_det_seed(53), make_det_seed(54), prefer_cuda);
        }));
    }

    // 3. Out-of-range int20 weight: W[1, 0, 0] = INT20_MAX + 1 = 524,288 (fits 3B int24, violates int20!)
    {
        auto bad = good_model;
        const size_t off = static_cast<size_t>(1U) * bad.tier.D * bad.tier.D * 3ULL;
        pack_int20(static_cast<int32_t>(INT20_MAX + 1LL), bad.W_packed.data() + off);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_setup(bad, tok, tmp.sub("i20"), 2, reg, make_det_seed(55), make_det_seed(56), prefer_cuda);
        }));
    }

    // 4. Non-zero W[0] anchor tile
    {
        auto bad = good_model;
        bad.W_packed[0] ^= 0x01U;
        const auto vault = tmp.sub("w0");
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_setup(bad, tok, vault, 2, reg, make_det_seed(57), make_det_seed(58), prefer_cuda);
        }));
        if (fs::is_directory(vault)) {
            for (const auto& entry : fs::directory_iterator(vault)) {
                ARCHZKP_CHECK(!entry.path().filename().string().starts_with("static_merkle.cache"));
            }
        }
    }

    // 5. RMSNorm pivot-barrier violation: set pivot_norm[g] = src_norm[u] (violates src_norm < pivot_norm)
    {
        auto bad = good_model;
        bool mutated = false;
        for (uint32_t u = 0; u < bad.tier.B_norm; ++u) {
            if (bad.is_real_norm[u] == 1U && bad.src_norm[u] >= 1U) {
                bad.pivot_norm[bad.grp_id[u]] = bad.src_norm[u];
                mutated = true;
                break;
            }
        }
        ARCHZKP_CHECK(mutated);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_setup(bad, tok, tmp.sub("piv"), 2, reg, make_det_seed(59), make_det_seed(60), prefer_cuda);
        }));
    }

    // 6. Direct verifier rejection against tampered SetupProof & PublicStaticCommitment
    const std::string mv = tmp.sub("good_mv");
    const auto su = prove_setup(good_model, tok, mv, 2, reg, make_det_seed(61), make_det_seed(62), prefer_cuda);
    ARCHZKP_CHECK(verify_setup(su.master_cm, tok, su.proof, reg) == su.master_digest);

    // 6a. Flip 1 bit in static_master_root
    {
        auto bad_cm = su.master_cm;
        bad_cm.static_master_root[0] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(bad_cm, tok, su.proof, reg); }));
    }
    // 6b. Mark commitment as replica -> verify_setup must reject
    {
        auto bad_cm = su.master_cm;
        bad_cm.is_replica = true;
        bad_cm.linked_master_digest = su.master_digest;
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(bad_cm, tok, su.proof, reg); }));
    }
    // 6c. Tamper aux_tree_root
    {
        auto bad_p = su.proof;
        bad_p.aux_tree_root[3] ^= 0x80U;
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, tok, bad_p, reg); }));
    }
    // 6d. Tamper ZeroCheck proof
    {
        auto bad_p = su.proof;
        bad_p.pw_proofs[0].hs += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, tok, bad_p, reg); }));
    }
    // 6e. Tamper T_u16 LogUp-GKR proof
    {
        auto bad_p = su.proof;
        bad_p.u16_logup_proof.root_zero_gate.hs += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, tok, bad_p, reg); }));
    }
    // 6f. Tamper SSA structural LogUp-GKR proof
    {
        auto bad_p = su.proof;
        bad_p.structural_logup_proofs[7].root_zero_gate.hs += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, tok, bad_p, reg); }));
    }
    // 6g. Tamper BAT-sigma PCS proof
    {
        auto bad_p = su.proof;
        bad_p.pcs_proof.tau_init += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, tok, bad_p, reg); }));
    }
    // 6h. Tampered tokenizer digest/contents
    {
        auto bad_tok = tok;
        bad_tok.valid_vocab[3] = 0U;
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su.master_cm, bad_tok, su.proof, reg); }));
    }

    // 7. JOHNSON_OOD Commitment-Time Static OOD Anchor tamper checks (cm.static_ood_evals & b0_static_ood)
    {
        const auto reg_j = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
        const std::string mv_j = tmp.sub("jh_mv");
        const std::string rv_j = tmp.sub("jh_rv");
        const auto su_j = prove_setup(good_model, tok, mv_j, 2ULL, reg_j, make_det_seed(63), make_det_seed(64), prefer_cuda);
        ARCHZKP_CHECK(su_j.master_cm.static_ood_evals.size() ==
                      static_cast<size_t>(static_master_m_rows(good_model.tier)));
        ARCHZKP_CHECK(su_j.proof.pcs_proof.tree_proofs[0].b0_static_ood.size() == 1U);
        ARCHZKP_CHECK(su_j.proof.pcs_proof.tree_proofs[1].b0_static_ood.empty());
        const Digest256 m_j_dig = verify_setup(su_j.master_cm, tok, su_j.proof, reg_j);
        ARCHZKP_CHECK(m_j_dig == su_j.master_digest);

        // Save/load_from_file exact size check for JOHNSON_OOD PublicStaticCommitment
        const std::string cm_j_file = tmp.sub("cm_j.bin");
        su_j.master_cm.save_to_file(cm_j_file);
        const auto loaded_j = PublicStaticCommitment::load_from_file(cm_j_file);
        ARCHZKP_CHECK(loaded_j.static_ood_evals == su_j.master_cm.static_ood_evals);
        ARCHZKP_CHECK(loaded_j.commitment_digest() == su_j.master_digest);

        // 7a. Tamper cm.static_ood_evals in verify_setup -> REJECTED!
        {
            auto bad_cm = su_j.master_cm;
            bad_cm.static_ood_evals[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(bad_cm, tok, su_j.proof, reg_j); }));
        }
        // 7b. Tamper b0_static_ood in SetupProof -> REJECTED!
        {
            auto bad_p = su_j.proof;
            bad_p.pcs_proof.tree_proofs[0].b0_static_ood[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { (void)verify_setup(su_j.master_cm, tok, bad_p, reg_j); }));
        }
        // 7c. Tamper master_cm.static_ood_evals in prove_replica_link -> rejected pre-flight with 0 quota burned!
        {
            auto bad_cm = su_j.master_cm;
            bad_cm.static_ood_evals.back() += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_replica_link(good_model, bad_cm, mv_j, tmp.sub("jh_bad_rv"), 4ULL,
                                         reg_j, make_det_seed(65), make_det_seed(66), prefer_cuda);
            }));
            ARCHZKP_CHECK(ModelVault(mv_j).used_queries() == 0ULL);
        }
        // 7d. Valid JOHNSON_OOD ReplicaLink + tamper replica_cm.static_ood_evals & b0_static_ood on Tree 0/1!
        const auto lk_j = prove_replica_link(good_model, su_j.master_cm, mv_j, rv_j, 4ULL,
                                             reg_j, make_det_seed(67), make_det_seed(68), prefer_cuda);
        ARCHZKP_CHECK(lk_j.replica_cm.static_ood_evals.size() ==
                      static_cast<size_t>(static_master_m_rows(good_model.tier)));
        ARCHZKP_CHECK(lk_j.proof.pcs_proof.tree_proofs[0].b0_static_ood.size() == 1U);
        ARCHZKP_CHECK(lk_j.proof.pcs_proof.tree_proofs[1].b0_static_ood.size() == 1U);
        ARCHZKP_CHECK(lk_j.proof.pcs_proof.tree_proofs[2].b0_static_ood.empty());
        ARCHZKP_CHECK(verify_replica_link(m_j_dig, su_j.master_cm, lk_j.replica_cm, lk_j.proof, reg_j) ==
                      lk_j.replica_digest);

        {
            auto bad_rep_cm = lk_j.replica_cm;
            bad_rep_cm.static_ood_evals[1] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)verify_replica_link(m_j_dig, su_j.master_cm, bad_rep_cm, lk_j.proof, reg_j);
            }));
        }
        for (size_t ti : {size_t(0), size_t(1)}) {
            auto bad_lk = lk_j.proof;
            bad_lk.pcs_proof.tree_proofs[ti].b0_static_ood[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)verify_replica_link(m_j_dig, su_j.master_cm, lk_j.replica_cm, bad_lk, reg_j);
            }));
        }
    }

    std::cout << "[PASS] Test 4: Negative Setup rejection (cyclic DAG, dup SSA, bad int20, W[0], pivot barrier, "
                 "tampered proofs + JOHNSON_OOD static_ood_evals/b0_static_ood tampers)\n";
}

void test_negative_link_mutation_and_quota(const StaticModelBundle& good_model,
                                           const TokenizerSpec& tok,
                                           bool prefer_cuda) {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    TempDirGuard tmp("neg_link");

    // 1. Master vault with max_replica_links = 2
    const std::string mv = tmp.sub("master_vault_q2");
    const auto su = prove_setup(good_model, tok, mv, /*max_replica_links=*/2ULL, reg,
                                make_det_seed(70), make_det_seed(71), prefer_cuda);
    const Digest256 master_dig = verify_setup(su.master_cm, tok, su.proof, reg);

    // Refuse overwriting an existing vault
    ARCHZKP_CHECK(expect_throws([&]() {
        (void)prove_setup(good_model, tok, mv, 2ULL, reg, make_det_seed(70), make_det_seed(71), prefer_cuda);
    }));

    const ModelVault mv_handle(mv);
    ARCHZKP_CHECK(mv_handle.max_queries() == 2ULL && mv_handle.used_queries() == 0ULL);

    // Link #1 (quota 0 -> 1)
    const auto lk1 = prove_replica_link(
        good_model, su.master_cm, mv, tmp.sub("rep1"), 4ULL, reg,
        make_det_seed(72), make_det_seed(73), prefer_cuda);
    ARCHZKP_CHECK(lk1.master_link_index == 0ULL && mv_handle.used_queries() == 1ULL);
    ARCHZKP_CHECK(verify_replica_link(master_dig, su.master_cm, lk1.replica_cm, lk1.proof, reg) == lk1.replica_digest);

    // 1-bit weight mutation between C_{M,0} and C_{M,j}
    {
        auto mutated = good_model;
        const size_t off = static_cast<size_t>(1U) * mutated.tier.D * mutated.tier.D * 3ULL;
        const int32_t old_w = unpack_i24_3bytes(mutated.W_packed.data() + off);
        const int32_t new_w = (old_w == INT20_MAX) ? (old_w - 1) : (old_w + 1);
        pack_int20(new_w, mutated.W_packed.data() + off);
        mutated.validate(tok);  // Still a valid model, differs by 1 bit in W[1,0,0]!

        // (a) Commit mutated model as a forged replica commitment -> verifier rejects honest pi_link
        const auto fake_rep_tree = commit_static_master_tree(mutated, make_det_seed(74), 5ULL, reg, prefer_cuda);
        auto fake_rep_cm = lk1.replica_cm;
        fake_rep_cm.static_master_root = fake_rep_tree.root();
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(master_dig, su.master_cm, fake_rep_cm, lk1.proof, reg);
        }));

        // (b) Even an adversarial prover directly invoking ProverPcsSession across
        //     [master_tree(good), replica_tree(mutated), mask_tree] fails claim consistency!
        const auto master_tree = commit_static_master_tree(
            good_model, mv_handle.load().prf_seed, su.master_cm.max_openings, reg, prefer_cuda);
        const std::array<TableRegistration, 1> mregs = {TableRegistration::make("link/zero_anchor", {1U})};
        const auto mlay = JointMatrixLayout::build(
            2U, false, mregs, 1ULL, static_cast<uint64_t>(reg.per_opening_blinding_slots()), reg, true, 256ULL);
        const std::array<Fp, 1> z0 = {Fp::zero()};
        const std::array<std::span<const Fp>, 1> msp = {z0};
        const auto mtree = JointMasterTree::commit_fp(mlay, make_det_seed(75), msp, prefer_cuda);

        Transcript tr(DOMAIN_LINK_TRANSCRIPT);
        su.master_cm.absorb_into(tr, "link/master_cm");
        fake_rep_cm.absorb_into(tr, "link/replica_cm");
        ProverPcsSession bad_pcs(reg, make_det_seed(76), prefer_cuda);
        bad_pcs.register_tree(&master_tree, &tr);
        bad_pcs.register_tree(&fake_rep_tree, &tr);
        bad_pcs.register_tree(&mtree, &tr);
        for (uint32_t tbl = 0; tbl < NUM_STATIC_TABLES; ++tbl) {
            const auto rt = tr.squeeze_ext_vec("link/r_" + std::to_string(tbl), master_tree.layout().tables[tbl].log2_elems);
            LinearForm cl;
            cl.add_table_eval(0U, tbl, rt, ExtField::one());
            cl.add_table_eval(1U, tbl, rt, -ExtField::one());
            bad_pcs.add_claim(std::move(cl));
        }
        ARCHZKP_CHECK(expect_throws([&]() { (void)bad_pcs.finalize_and_prove(tr); }));
    }

    // Tampered verified_master_digest / linked_master_digest / is_replica / link_proof
    {
        auto bad_dig = master_dig;
        bad_dig[0] ^= 0xFFU;
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(bad_dig, su.master_cm, lk1.replica_cm, lk1.proof, reg);
        }));
    }
    {
        auto bad_rep = lk1.replica_cm;
        bad_rep.linked_master_digest[0] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(master_dig, su.master_cm, bad_rep, lk1.proof, reg);
        }));
    }
    {
        auto bad_lp = lk1.proof;
        bad_lp.link_mask_root[0] ^= 0x01U;
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(master_dig, su.master_cm, lk1.replica_cm, bad_lp, reg);
        }));
    }
    {
        auto bad_lp = lk1.proof;
        bad_lp.pcs_proof.tau_init += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(master_dig, su.master_cm, lk1.replica_cm, bad_lp, reg);
        }));
    }

    // Link #2 (quota 1 -> 2, consumes final slot!)
    const auto lk2 = prove_replica_link(
        good_model, su.master_cm, mv, tmp.sub("rep2"), 4ULL, reg,
        make_det_seed(77), make_det_seed(78), prefer_cuda);
    ARCHZKP_CHECK(lk2.master_link_index == 1ULL && mv_handle.used_queries() == 2ULL);
    ARCHZKP_CHECK(verify_replica_link(master_dig, su.master_cm, lk2.replica_cm, lk2.proof, reg) == lk2.replica_digest);

    // Link #3 -> MUST throw QuotaExhaustedError!
    ARCHZKP_CHECK(expect_throws_type<QuotaExhaustedError>([&]() {
        (void)prove_replica_link(
            good_model, su.master_cm, mv, tmp.sub("rep3"), 4ULL, reg,
            make_det_seed(79), make_det_seed(80), prefer_cuda);
    }));
    ARCHZKP_CHECK(mv_handle.used_queries() == 2ULL);

    // Permanently sealed master (max_replica_links = 0) -> immediate QuotaExhaustedError on first link!
    {
        const std::string mv0 = tmp.sub("master_vault_q0");
        const auto su0 = prove_setup(good_model, tok, mv0, /*max_replica_links=*/0ULL, reg,
                                     make_det_seed(81), make_det_seed(82), prefer_cuda);
        ARCHZKP_CHECK(verify_setup(su0.master_cm, tok, su0.proof, reg) == su0.master_digest);
        ARCHZKP_CHECK(ModelVault(mv0).is_sealed());
        ARCHZKP_CHECK(expect_throws_type<QuotaExhaustedError>([&]() {
            (void)prove_replica_link(
                good_model, su0.master_cm, mv0, tmp.sub("rep0"), 4ULL, reg,
                make_det_seed(83), make_det_seed(84), prefer_cuda);
        }));
    }

    std::cout << "[PASS] Test 5 & 6: 1-bit weight mutation rejection, tampered link rejection & atomic quota exhaustion\n";
}

// Helper: forge a raw LinkProof bypassing ModelVault to directly test verify_replica_link gates
ReplicaLinkProof forge_raw_link_proof(const JointMasterTree& master_tree,
                                      const PublicStaticCommitment& master_cm,
                                      const JointMasterTree& replica_tree,
                                      const PublicStaticCommitment& replica_cm,
                                      const RegimeParams& reg,
                                      const Seed256& seed,
                                      bool prefer_cuda) {
    const std::array<TableRegistration, 1> mregs = {TableRegistration::make("link/zero_anchor", {1U})};
    const auto mlay = JointMatrixLayout::build(
        2U, false, mregs, 1ULL, static_cast<uint64_t>(reg.per_opening_blinding_slots()), reg, true, 256ULL);
    const std::array<Fp, 1> z0 = {Fp::zero()};
    const std::array<std::span<const Fp>, 1> msp = {z0};
    const auto mtree = JointMasterTree::commit_fp(mlay, seed, msp, prefer_cuda);

    Transcript tr(DOMAIN_LINK_TRANSCRIPT);
    master_cm.absorb_into(tr, "link/master_cm");
    replica_cm.absorb_into(tr, "link/replica_cm");
    ProverPcsSession pcs(reg, make_det_seed(199), prefer_cuda);
    pcs.register_tree(&master_tree, &tr);
    pcs.register_tree(&replica_tree, &tr);
    pcs.register_tree(&mtree, &tr);
    for (uint32_t tbl = 0; tbl < NUM_STATIC_TABLES; ++tbl) {
        const auto rt = tr.squeeze_ext_vec("link/r_" + std::to_string(tbl),
                                           master_tree.layout().tables[tbl].log2_elems);
        LinearForm cl;
        cl.add_table_eval(0U, tbl, rt, ExtField::one());
        cl.add_table_eval(1U, tbl, rt, -ExtField::one());
        pcs.add_claim(std::move(cl));
    }
    ReplicaLinkProof lp;
    lp.link_mask_root = mtree.root();
    lp.pcs_proof = pcs.finalize_and_prove(tr);
    return lp;
}

void test_audit_m4_regressions(const StaticModelBundle& good_model,
                               const TokenizerSpec& tok,
                               bool prefer_cuda) {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    TempDirGuard tmp("audit_m4_reg");

    // ------------------------------------------------------------------------
    // (a) H-1: Permanently-sealed master (max_replica_links = 0, max_openings = 1)
    //          MUST be rejected by verify_replica_link even if ModelVault is bypassed!
    // ------------------------------------------------------------------------
    {
        const Seed256 seed_m0 = make_det_seed(110);
        const std::string mv0 = tmp.sub("h1_sealed_mv");
        const auto su0 = prove_setup(good_model, tok, mv0, /*max_replica_links=*/0ULL, reg,
                                     seed_m0, make_det_seed(111), prefer_cuda);
        const Digest256 m0_dig = verify_setup(su0.master_cm, tok, su0.proof, reg);
        ARCHZKP_CHECK(su0.master_cm.max_openings == 1ULL);

        const auto master_tree = commit_static_master_tree(
            good_model, ModelVault(mv0).load().prf_seed, 1ULL, reg, prefer_cuda);
        const auto rep_tree = commit_static_master_tree(good_model, make_det_seed(112), 5ULL, reg, prefer_cuda);
        PublicStaticCommitment rep_cm = su0.master_cm;
        rep_cm.is_replica = true;
        rep_cm.max_openings = 5ULL;
        rep_cm.static_master_root = rep_tree.root();
        rep_cm.linked_master_digest = m0_dig;

        const auto forged_lp = forge_raw_link_proof(
            master_tree, su0.master_cm, rep_tree, rep_cm, reg, make_det_seed(113), prefer_cuda);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(m0_dig, su0.master_cm, rep_cm, forged_lp, reg);
        }));
    }

    // ------------------------------------------------------------------------
    // (b) H-2: Self-link (replica_root == master_root) & PRF-seed reuse rejected!
    // ------------------------------------------------------------------------
    {
        const Seed256 seed_m = make_det_seed(120);
        const std::string mv = tmp.sub("h2_mv");
        const auto su = prove_setup(good_model, tok, mv, /*max_replica_links=*/2ULL, reg,
                                    seed_m, make_det_seed(121), prefer_cuda);
        const Digest256 m_dig = verify_setup(su.master_cm, tok, su.proof, reg);
        const ModelVault mv_h(mv);
        const Seed256 master_vault_seed = mv_h.load().prf_seed;

        // Reusing master PRF seed in prove_replica_link throws AND burns 0 master quota!
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_replica_link(good_model, su.master_cm, mv, tmp.sub("h2_rep_same_seed"),
                                     2ULL, reg, master_vault_seed, make_det_seed(122), prefer_cuda);
        }));
        ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);

        // Bypassing prover to forge a self-link proof (replica_root == master_root) -> verify_replica_link REJECTS!
        const auto m_tree = commit_static_master_tree(good_model, master_vault_seed, 3ULL, reg, prefer_cuda);
        PublicStaticCommitment self_rep = su.master_cm;
        self_rep.is_replica = true;
        self_rep.max_openings = 3ULL;
        self_rep.static_master_root = su.master_cm.static_master_root;
        self_rep.linked_master_digest = m_dig;

        const auto self_lp = forge_raw_link_proof(
            m_tree, su.master_cm, m_tree, self_rep, reg, make_det_seed(123), prefer_cuda);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)verify_replica_link(m_dig, su.master_cm, self_rep, self_lp, reg);
        }));
    }

    // ------------------------------------------------------------------------
    // (c) M-1: Failed pre-flight checks in prove_replica_link burn 0 master quota!
    // ------------------------------------------------------------------------
    {
        const Seed256 seed_m = make_det_seed(130);
        const std::string mv = tmp.sub("m1_mv");
        const auto su = prove_setup(good_model, tok, mv, /*max_replica_links=*/1ULL, reg,
                                    seed_m, make_det_seed(131), prefer_cuda);
        const Digest256 m_dig = verify_setup(su.master_cm, tok, su.proof, reg);
        const ModelVault mv_h(mv);
        ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);

        // Pre-flight failure 1: replica_vault_dir == master_vault_dir
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_replica_link(good_model, su.master_cm, mv, mv, 4ULL, reg,
                                     make_det_seed(132), make_det_seed(133), prefer_cuda);
        }));
        ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);

        // Pre-flight failure 2: replica_vault_dir already has vault_header.bin
        const std::string existing_rv = tmp.sub("m1_existing_rv");
        fs::create_directories(existing_rv);
        {
            std::ofstream ofs(existing_rv + "/vault_header.bin", std::ios::binary);
            ofs.put('x');
        }
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_replica_link(good_model, su.master_cm, mv, existing_rv, 4ULL, reg,
                                     make_det_seed(134), make_det_seed(135), prefer_cuda);
        }));
        ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);

        // Pre-flight failure 3: mismatched q_pcs regime (make_production(CA_D2, 8) vs make_fast_test(CA_D2))
        const auto wrong_q_reg = RegimeParams::make_production(SecurityRegime::CA_D2, reg.pow_bits);
        ARCHZKP_CHECK(wrong_q_reg.q_pcs != reg.q_pcs);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_replica_link(good_model, su.master_cm, mv, tmp.sub("m1_wrong_q"), 4ULL,
                                     wrong_q_reg, make_det_seed(136), make_det_seed(137), prefer_cuda);
        }));
        ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);

        // Pre-flight failure 4: mutated model (1-bit weight flip)
        {
            auto mut = good_model;
            const size_t off = static_cast<size_t>(1U) * mut.tier.D * mut.tier.D * 3ULL;
            const int32_t old_w = unpack_i24_3bytes(mut.W_packed.data() + off);
            pack_int20((old_w == INT20_MAX) ? (old_w - 1) : (old_w + 1), mut.W_packed.data() + off);
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_replica_link(mut, su.master_cm, mv, tmp.sub("m1_mut"), 4ULL, reg,
                                         make_det_seed(138), make_det_seed(139), prefer_cuda);
            }));
            ARCHZKP_CHECK(mv_h.used_queries() == 0ULL);
        }

        // Subsequent valid link MUST succeed on the single quota slot!
        const auto ok_lk = prove_replica_link(
            good_model, su.master_cm, mv, tmp.sub("m1_ok_rep"), 4ULL, reg,
            make_det_seed(140), make_det_seed(141), prefer_cuda);
        ARCHZKP_CHECK(ok_lk.master_link_index == 0ULL && mv_h.used_queries() == 1ULL);
        ARCHZKP_CHECK(verify_replica_link(m_dig, su.master_cm, ok_lk.replica_cm, ok_lk.proof, reg) ==
                      ok_lk.replica_digest);
    }

    // ------------------------------------------------------------------------
    // (d) Bypassed-StaticModelBundle::validate() raw-table circuit soundness checks:
    //     directly verify that tampered committed Fp tables / modular-inverse limbs
    //     cannot satisfy the Setup IOP relations & verify_setup!
    // ------------------------------------------------------------------------
    {
        // 1. Modular-inverse wraparound attack on W_hi = inv(4096) mod P & beta_hi = inv(256) mod P:
        //    Confirm 4096 * inv(4096) == 1 (in T_u16!), YET inv(4096) itself is NOT in T_u16!
        const Fp inv4096 = Fp::from_raw_unchecked(4096ULL).inv();
        const Fp inv256 = Fp::from_raw_unchecked(256ULL).inv();
        ARCHZKP_CHECK((inv4096 * Fp::from_raw_unchecked(4096ULL)) == Fp::one());
        ARCHZKP_CHECK(inv4096.v >= T_U16_SIZE);
        ARCHZKP_CHECK((inv256 * Fp::from_raw_unchecked(256ULL)) == Fp::one());
        ARCHZKP_CHECK(inv256.v >= T_U16_SIZE);

        // Build a raw bypassed-validate tree for a mutated model (W[0,D-1,D-1]=1) and verify
        // that OpenPublic W[0] claim in ProverPcsSession fails!
        {
            auto bad_w0 = good_model;
            const size_t last_w0 = (static_cast<size_t>(bad_w0.tier.D) * bad_w0.tier.D - 1ULL) * 3ULL;
            pack_int20(1, bad_w0.W_packed.data() + last_w0);
            const auto bad_tree = commit_static_master_tree(bad_w0, make_det_seed(150), 2ULL, reg, prefer_cuda);

            const std::array<TableRegistration, 1> mregs = {TableRegistration::make("m", {1U})};
            const auto mlay = JointMatrixLayout::build(
                1U, false, mregs, 1ULL, static_cast<uint64_t>(reg.per_opening_blinding_slots()), reg, true, 128ULL);
            const std::array<Fp, 1> z0 = {Fp::zero()};
            const std::array<std::span<const Fp>, 1> msp = {z0};
            const auto mtree = JointMasterTree::commit_fp(mlay, make_det_seed(151), msp, prefer_cuda);

            Transcript tr(DOMAIN_SETUP_TRANSCRIPT);
            ProverPcsSession pcs(reg, make_det_seed(152), prefer_cuda);
            pcs.register_tree(&bad_tree, &tr);
            pcs.register_tree(&mtree, &tr);
            const uint32_t l_d = log2_exact_u64(bad_w0.tier.D);
            const uint32_t l_r = log2_exact_u64(bad_w0.tier.R_cap);
            const auto aw_k = tr.squeeze_ext_vec("su/alpha_wk", l_d);
            const auto aw_c = tr.squeeze_ext_vec("su/alpha_wc", l_d);
            const std::array<std::vector<ExtField>, 3> axes = {std::vector<ExtField>(l_r, ExtField::zero()), aw_k, aw_c};
            pcs.add_open_public_claim(0U, ST_W, join_axis_points(axes), ExtField::zero());
            ARCHZKP_CHECK(expect_throws([&]() { (void)pcs.finalize_and_prove(tr); }));
        }

        // Bypassed-validate SSA double-write + dropped-writer (same total active count!) fails LogUp-GKR!
        {
            auto bad_ssa = good_model;
            uint32_t first_lin = UINT32_MAX, second_lin = UINT32_MAX;
            for (uint32_t u = 0; u < bad_ssa.tier.N_lin; ++u) {
                if (bad_ssa.is_real_lin[u] == 1U) {
                    if (first_lin == UINT32_MAX) first_lin = u;
                    else { second_lin = u; break; }
                }
            }
            ARCHZKP_CHECK(first_lin != UINT32_MAX && second_lin != UINT32_MAX);
            bad_ssa.dst_lin[second_lin] = bad_ssa.dst_lin[first_lin];  // Double-write + orphan active drawer!
            const auto bad_tree = commit_static_master_tree(bad_ssa, make_det_seed(153), 2ULL, reg, prefer_cuda);
            const std::array<TableRegistration, 1> mregs = {TableRegistration::make("m", {1U})};
            const auto mlay = JointMatrixLayout::build(
                1U, false, mregs, 1ULL, static_cast<uint64_t>(reg.per_opening_blinding_slots()), reg, true, 1024ULL);
            const std::array<Fp, 1> z0 = {Fp::zero()};
            const std::array<std::span<const Fp>, 1> msp = {z0};
            const auto mtree = JointMasterTree::commit_fp(mlay, make_det_seed(154), msp, prefer_cuda);

            Transcript tr(DOMAIN_SETUP_TRANSCRIPT);
            ProverPcsSession pcs(reg, make_det_seed(155), prefer_cuda);
            pcs.register_tree(&bad_tree, &tr);
            pcs.register_tree(&mtree, &tr);

            const auto& t = bad_ssa.tier;
            auto mk_ref = [](const char* lbl, StaticTableIdx tid, uint32_t len) {
                return PcsColRef{lbl, 0U, static_cast<uint32_t>(tid), {len}, {}, false, false, false};
            };
            auto mk_q = [&](const char* lbl, StaticTableIdx col_id, StaticTableIdx mu_id, uint32_t len) {
                LogUpQuerySpec s;
                s.label = lbl;
                s.full_shape = {len};
                s.cols = {LookupAffineCol::from_priv(mk_ref(lbl, col_id, len))};
                s.mu_is_public = false;
                s.mu_priv = mk_ref("mu", mu_id, len);
                return s;
            };
            LogUpQuerySpec q0;
            q0.label = "wr_zero";
            q0.full_shape = {1U};
            q0.cols = {LookupAffineCol::from_pub(PublicCol::const_fp({1U}, Fp::zero(), "zero_drawer"))};
            q0.mu_is_public = true;
            q0.mu_pub = PublicCol::const_one({1U});
            const std::vector<LogUpQuerySpec> qlist = {
                q0,
                mk_q("wr_emb", ST_DST_EMB, ST_IS_REAL_EMB, t.B_emb_max),
                mk_q("wr_lin", ST_DST_LIN, ST_IS_REAL_LIN, t.N_lin),
                mk_q("wr_norm", ST_DST_NORM, ST_IS_REAL_NORM, t.B_norm),
                mk_q("wr_rope", ST_DST_ROPE, ST_IS_REAL_ROPE, t.B_rope),
                mk_q("wr_swi", ST_DST_SWIGLU, ST_IS_REAL_SWIGLU, t.B_swiglu),
                mk_q("wr_attn", ST_DST_O, ST_IS_REAL_ATTN, t.B_attn),
            };
            LogUpTableSpec tbl;
            tbl.label = "active_drawers_wr";
            tbl.full_shape = {t.S_cap};
            tbl.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.S_cap}, {}, "s_id"))};
            tbl.mult_is_public = false;
            tbl.mult_priv = mk_ref("active_drawer", ST_ACTIVE_DRAWER, t.S_cap);
            ARCHZKP_CHECK(expect_throws([&]() { (void)prove_logup_gkr("su/lu_ssa_writes", qlist, tbl, pcs, tr); }));
        }
    }

    // ------------------------------------------------------------------------
    // (e) L-1 & H-3: All 6 tiers (TINY/SMALL/0.5B/1.5B/3B/8B) layout/mask-slot bounds &
    //                8B SetupProof deserialize + verify_setup layer k=32 UBSan test!
    // ------------------------------------------------------------------------
    {
        for (const auto reg_enum : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
            const auto reg_p = RegimeParams::make_production(reg_enum, 28U);
            for (const char* tid : {"TINY", "SMALL", "0.5B", "1.5B", "3B", "8B"}) {
                const auto tier = TierConfig::get(tid);
                const auto sm_lay = build_static_master_layout(tier, 2ULL, reg_p);
                ARCHZKP_CHECK(static_master_m_rows(tier) == sm_lay.m_rows);
                ARCHZKP_CHECK(sm_lay.rate_inv == 8U);
                if (sm_lay.b_tail <= sm_lay.k_data && sm_lay.k_zk <= sm_lay.k_data) {
                    ARCHZKP_CHECK(sm_lay.k_msg == sm_lay.k_data);
                }
                const size_t su_bytes = SetupProof::exact_wire_bytes(tier, 2ULL, reg_p);
                const size_t lk_bytes = ReplicaLinkProof::exact_wire_bytes(tier, 2ULL, tier.Q_rep_default + 1ULL, reg_p);
                ARCHZKP_CHECK(su_bytes > 0 && lk_bytes > 0);
            }
        }

        // 8B tier H-3 regression: deserialize full 8B SetupProof (l_w = 33 -> layer k = 32!)
        // and run verify_setup under UBSan (must reach PCS without 1U << 32 UB or header mismatch!)
        const auto tier_8b = TierConfig::get("8B");
        const auto tok_8b = make_tokenizer(256U, tier_8b.D);
        const size_t sz_8b = SetupProof::exact_wire_bytes(tier_8b, 2ULL, reg);
        std::vector<uint8_t> raw_8b(sz_8b, 0U);
        std::memcpy(raw_8b.data(), AZKP_SU_MAGIC, 8);
        BinaryReader br_8b(raw_8b);
        SetupProof p8b = SetupProof::deserialize(br_8b, tier_8b, 2ULL, reg);
        ARCHZKP_CHECK(br_8b.eof());
        ARCHZKP_CHECK(p8b.u16_logup_proof.query_trees[0].log2_size == 33U);
        ARCHZKP_CHECK(p8b.u16_logup_proof.query_trees[0].layer_proofs.back().num_vars == 32U);

        // Set non-zero z_nz so verify_logup_gkr executes ALL GKR layers including k = 32!
        p8b.u16_logup_proof.z_nz = ExtField::one();
        for (auto& lp : p8b.structural_logup_proofs) {
            lp.z_nz = ExtField::one();
        }
        PublicStaticCommitment cm_8b;
        cm_8b.protocol_version = PROTOCOL_VERSION;
        cm_8b.tier_id = "8B";
        cm_8b.regime = reg.regime;
        cm_8b.pow_bits = reg.pow_bits;
        cm_8b.is_replica = false;
        cm_8b.max_openings = 2ULL;
        cm_8b.tokenizer_digest = tok_8b.tokenizer_digest;
        cm_8b.static_master_root = make_det_seed(160);
        cm_8b.linked_master_digest = Digest256{};

        bool threw = false;
        std::string err_msg;
        try {
            (void)verify_setup(cm_8b, tok_8b, p8b, reg);
        } catch (const std::exception& ex) {
            threw = true;
            err_msg = ex.what();
        }
        ARCHZKP_CHECK(threw);
        // Must NOT fail with k=32 ZeroCheck header mismatch or z_nz==0; must reach PCS verification!
        ARCHZKP_CHECK(err_msg.find("ZeroCheckProof header mismatch") == std::string::npos);
        ARCHZKP_CHECK(err_msg.find("z_nz") == std::string::npos);
    }

    // ------------------------------------------------------------------------
    // (f) Round-1 Audit Regressions:
    //     1. Two prove_replica_link calls with the EXACT SAME replica_prf_seed & session_seed
    //        produce DIFFERENT replica_cm.static_master_root & vault prf_seeds, and BOTH verify!
    //     2. Existing vault.bin / counter.bin in replica_vault_dir rejected with 0 master quota burned!
    //     3. SetupProof / ReplicaLinkProof / PublicStaticCommitment load_from_file pre-allocation exact size checks!
    // ------------------------------------------------------------------------
    {
        const std::string mv_dup = tmp.sub("hedge_mv");
        const auto su_dup = prove_setup(good_model, tok, mv_dup, /*max_replica_links=*/3ULL, reg,
                                        make_det_seed(170), make_det_seed(171), prefer_cuda);
        const Digest256 m_dup_dig = verify_setup(su_dup.master_cm, tok, su_dup.proof, reg);
        const ModelVault mv_dup_h(mv_dup);

        // Pre-existing vault.bin / counter.bin MUST be rejected without burning master quota
        for (const char* legacy_file : {"vault.bin", "counter.bin"}) {
            const std::string bad_rv = tmp.sub(std::string("existing_") + legacy_file);
            fs::create_directories(bad_rv);
            {
                std::ofstream ofs(bad_rv + "/" + legacy_file, std::ios::binary);
                ofs.put('z');
            }
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_replica_link(good_model, su_dup.master_cm, mv_dup, bad_rv, 4ULL, reg,
                                         make_det_seed(172), make_det_seed(173), prefer_cuda);
            }));
            ARCHZKP_CHECK(mv_dup_h.used_queries() == 0ULL);
        }

        // Two links with IDENTICAL replica_prf_seed AND IDENTICAL session_seed
        const Seed256 same_rep_seed = make_det_seed(174);
        const Seed256 same_sess_seed = make_det_seed(175);
        const std::string rv_a = tmp.sub("hedge_rep_a");
        const std::string rv_b = tmp.sub("hedge_rep_b");

        const auto lk_a = prove_replica_link(
            good_model, su_dup.master_cm, mv_dup, rv_a, 4ULL, reg, same_rep_seed, same_sess_seed, prefer_cuda);
        const auto lk_b = prove_replica_link(
            good_model, su_dup.master_cm, mv_dup, rv_b, 4ULL, reg, same_rep_seed, same_sess_seed, prefer_cuda);

        ARCHZKP_CHECK(lk_a.master_link_index == 0ULL && lk_b.master_link_index == 1ULL);
        ARCHZKP_CHECK(lk_a.replica_cm.static_master_root != lk_b.replica_cm.static_master_root);
        ARCHZKP_CHECK(lk_a.replica_digest != lk_b.replica_digest);
        ARCHZKP_CHECK(lk_a.proof.link_mask_root != lk_b.proof.link_mask_root);
        ARCHZKP_CHECK(ModelVault(rv_a).load().prf_seed != ModelVault(rv_b).load().prf_seed);

        ARCHZKP_CHECK(verify_replica_link(m_dup_dig, su_dup.master_cm, lk_a.replica_cm, lk_a.proof, reg) ==
                      lk_a.replica_digest);
        ARCHZKP_CHECK(verify_replica_link(m_dup_dig, su_dup.master_cm, lk_b.replica_cm, lk_b.proof, reg) ==
                      lk_b.replica_digest);

        // Exact file size validation on SetupProof, ReplicaLinkProof & PublicStaticCommitment load_from_file
        const std::string cm_file = tmp.sub("cm.bin");
        const std::string su_file = tmp.sub("su.bin");
        const std::string lk_file = tmp.sub("lk.bin");
        lk_a.replica_cm.save_to_file(cm_file);
        su_dup.proof.save_to_file(su_file);
        lk_a.proof.save_to_file(lk_file);

        const auto cm_loaded = PublicStaticCommitment::load_from_file(cm_file);
        const auto su_loaded = SetupProof::load_from_file(su_file, good_model.tier, su_dup.master_cm.max_openings, reg);
        const auto lk_loaded = ReplicaLinkProof::load_from_file(
            lk_file, good_model.tier, su_dup.master_cm.max_openings, lk_a.replica_cm.max_openings, reg);
        ARCHZKP_CHECK(cm_loaded.commitment_digest() == lk_a.replica_digest);
        ARCHZKP_CHECK(verify_setup(su_dup.master_cm, tok, su_loaded, reg) == m_dup_dig);
        ARCHZKP_CHECK(verify_replica_link(m_dup_dig, su_dup.master_cm, cm_loaded, lk_loaded, reg) == lk_a.replica_digest);

        for (const std::string& p : {cm_file, su_file, lk_file}) {
            std::ofstream app(p, std::ios::binary | std::ios::app);
            app.put('\x00');
        }
        ARCHZKP_CHECK(expect_throws([&]() { (void)PublicStaticCommitment::load_from_file(cm_file); }));
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)SetupProof::load_from_file(su_file, good_model.tier, su_dup.master_cm.max_openings, reg);
        }));
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)ReplicaLinkProof::load_from_file(
                lk_file, good_model.tier, su_dup.master_cm.max_openings, lk_a.replica_cm.max_openings, reg);
        }));
    }

    // ------------------------------------------------------------------------
    // (g) Round-2 Audit Regressions:
    //     1. generate_csprng_seed() returns distinct non-zero 32B OS CSPRNG seeds
    //     2. Two prove_setup calls with IDENTICAL master_prf_seed & session_seed produce
    //        DISTINCT static_master_root, vault prf_seed & aux_tree_root, and BOTH verify!
    //     3. Overflowing replica_max_queries fails layout validation BEFORE consuming master quota!
    //     4. Concurrent prove_replica_link calls targeting the SAME replica_vault_dir serialize
    //        via .vault_init.lock so exactly 1 succeeds and ONLY 1 master link slot is consumed!
    // ------------------------------------------------------------------------
    {
        const Seed256 r1 = generate_csprng_seed();
        const Seed256 r2 = generate_csprng_seed();
        const Seed256 zero_seed{};
        ARCHZKP_CHECK(r1 != zero_seed && r2 != zero_seed && r1 != r2);

        // 2. Identical caller seeds -> distinct hedged master roots (including max_replica_links = 0!)
        const Seed256 same_master_seed = make_det_seed(201);
        const Seed256 same_setup_sess = make_det_seed(202);
        const std::string mv_s1 = tmp.sub("r2_setup_same_1");
        const std::string mv_s2 = tmp.sub("r2_setup_same_2");
        const auto su1 = prove_setup(good_model, tok, mv_s1, /*max_replica_links=*/0ULL, reg,
                                     same_master_seed, same_setup_sess, prefer_cuda);
        const auto su2 = prove_setup(good_model, tok, mv_s2, /*max_replica_links=*/0ULL, reg,
                                     same_master_seed, same_setup_sess, prefer_cuda);
        ARCHZKP_CHECK(su1.master_cm.static_master_root != su2.master_cm.static_master_root);
        ARCHZKP_CHECK(su1.master_digest != su2.master_digest);
        ARCHZKP_CHECK(su1.proof.aux_tree_root != su2.proof.aux_tree_root);
        ARCHZKP_CHECK(ModelVault(mv_s1).load().prf_seed != ModelVault(mv_s2).load().prf_seed);
        ARCHZKP_CHECK(verify_setup(su1.master_cm, tok, su1.proof, reg) == su1.master_digest);
        ARCHZKP_CHECK(verify_setup(su2.master_cm, tok, su2.proof, reg) == su2.master_digest);

        // 3. Overflowing replica_max_queries fails pre-quota layout validation with 0 master quota burned!
        const std::string mv_r2 = tmp.sub("r2_link_mv");
        const auto su_r2 = prove_setup(good_model, tok, mv_r2, /*max_replica_links=*/2ULL, reg,
                                       make_det_seed(203), make_det_seed(204), prefer_cuda);
        const Digest256 m_r2_dig = verify_setup(su_r2.master_cm, tok, su_r2.proof, reg);
        const ModelVault mv_r2_h(mv_r2);
        ARCHZKP_CHECK(mv_r2_h.used_queries() == 0ULL);
        check_published_static_cache(mv_r2);

        ARCHZKP_CHECK(expect_throws([&]() {
            (void)prove_replica_link(good_model, su_r2.master_cm, mv_r2, tmp.sub("r2_overflow_rep"),
                                     /*replica_max_queries=*/(1ULL << 40), reg,
                                     make_det_seed(205), make_det_seed(206), prefer_cuda);
        }));
        ARCHZKP_CHECK(mv_r2_h.used_queries() == 0ULL);

        // The upper slab still authenticates on both cache hits. Only the reservation winner
        // reaches the corrupt leaf tile and repairs the master, using the same link quota slot.
        const auto master_layout = build_static_master_layout(good_model.tier, su_r2.master_cm.max_openings, reg);
        corrupt_small_cache_leaves(fs::path(mv_r2) / "static_merkle.cache", master_layout.n_code);
        const std::string shared_rv = tmp.sub("r2_race_same_rv");
        std::atomic<int> ok_count{0};
        std::atomic<int> err_count{0};
        std::mutex res_mtx;
        ReplicaLinkResult winner_res;
        std::vector<std::thread> racers;
        for (int idx = 0; idx < 2; ++idx) {
            racers.emplace_back([&, idx]() {
                try {
                    auto res = prove_replica_link(
                        good_model, su_r2.master_cm, mv_r2, shared_rv, 4ULL, reg,
                        make_det_seed(static_cast<uint8_t>(210 + idx)),
                        make_det_seed(static_cast<uint8_t>(220 + idx)),
                        false);
                    {
                        std::lock_guard<std::mutex> lk(res_mtx);
                        winner_res = std::move(res);
                    }
                    ok_count.fetch_add(1);
                } catch (const std::exception&) {
                    err_count.fetch_add(1);
                }
            });
        }
        for (auto& th : racers) th.join();
        ARCHZKP_CHECK(ok_count.load() == 1 && err_count.load() == 1);
        ARCHZKP_CHECK(mv_r2_h.used_queries() == 1ULL);
        check_published_static_cache(shared_rv);
        ARCHZKP_CHECK(verify_replica_link(m_r2_dig, su_r2.master_cm, winner_res.replica_cm, winner_res.proof, reg) ==
                      winner_res.replica_digest);
    }

    std::cout << "[PASS] Test 7: Audit-M4 regressions (H-1 sealed master, H-2 self-link/seed reuse, "
                 "M-1 0-quota pre-flight, hedged setup & replica seeds, exact load_from_file, "
                 "pre-quota layout check, concurrent .vault_init.lock, 8B k=32 UBSan)\n";
}

void test_consuming_setup_link_and_gpu_parity(StaticModelBundle good_model,
                                              const TokenizerSpec& tok,
                                              bool prefer_cuda) {
    TempDirGuard tmp("consuming_apis");
    const auto tier = TierConfig::get(good_model.tier.tier_id);
    pack_int20(-524288, good_model.W_packed.data() + static_cast<size_t>(tier.D) * tier.D * 3);

    // 1. Positive prove_setup_consuming -> verify_setup -> prove_replica_link_consuming -> verify_replica_link
    //    across all 3 regimes (JOHNSON_OOD, CA_D2, STRICT_D3), asserting early W_packed release!
    uint8_t seed_tag = 230U;
    for (const auto reg_enum : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
        const auto reg = RegimeParams::make_fast_test(reg_enum);
        const std::string mv_dir = tmp.sub("mv_" + std::to_string(static_cast<int>(reg_enum)));
        const std::string rv_dir = tmp.sub("rv_" + std::to_string(static_cast<int>(reg_enum)));

        const Seed256 su_seed_m = make_det_seed(seed_tag++);
        const Seed256 su_seed_s = make_det_seed(seed_tag++);
        StaticModelBundle su_model = good_model;
        ARCHZKP_CHECK(!su_model.W_packed.empty());
        const auto su_res = prove_setup_consuming(
            std::move(su_model), tok, mv_dir, /*max_replica_links=*/3ULL, reg,
            su_seed_m, su_seed_s, prefer_cuda);
        ARCHZKP_CHECK(su_model.W_packed.empty() && su_model.W_packed.capacity() == 0ULL);

        BinaryWriter cm0_w, su_w;
        su_res.master_cm.serialize(cm0_w);
        su_res.proof.serialize(su_w);
        ARCHZKP_CHECK(cm0_w.size() == PublicStaticCommitment::exact_wire_bytes(tier, reg_enum));
        ARCHZKP_CHECK(su_w.size() == SetupProof::exact_wire_bytes(tier, su_res.master_cm.max_openings, reg));

        BinaryReader cm0_r(cm0_w.data()), su_r(su_w.data());
        const auto parsed_cm0 = PublicStaticCommitment::deserialize(cm0_r);
        const auto parsed_su = SetupProof::deserialize(su_r, tier, parsed_cm0.max_openings, reg);
        ARCHZKP_CHECK(cm0_r.eof() && su_r.eof());
        const Digest256 verified_m_dig = verify_setup(parsed_cm0, tok, parsed_su, reg);
        ARCHZKP_CHECK(verified_m_dig == su_res.master_digest);

        const Seed256 lk_seed_r = make_det_seed(seed_tag++);
        const Seed256 lk_seed_s = make_det_seed(seed_tag++);
        StaticModelBundle lk_model = good_model;
        ARCHZKP_CHECK(!lk_model.W_packed.empty());
        const auto lk_res = prove_replica_link_consuming(
            std::move(lk_model), parsed_cm0, mv_dir, rv_dir, /*replica_max_queries=*/6ULL, reg,
            lk_seed_r, lk_seed_s, prefer_cuda);
        ARCHZKP_CHECK(lk_model.W_packed.empty() && lk_model.W_packed.capacity() == 0ULL);
        ARCHZKP_CHECK(lk_res.master_link_index == 0ULL);
        ARCHZKP_CHECK(lk_res.replica_cm.is_replica);
        ARCHZKP_CHECK(lk_res.replica_cm.linked_master_digest == verified_m_dig);
        ARCHZKP_CHECK(lk_res.replica_cm.static_master_root != parsed_cm0.static_master_root);

        BinaryWriter cmj_w, lk_w;
        lk_res.replica_cm.serialize(cmj_w);
        lk_res.proof.serialize(lk_w);
        ARCHZKP_CHECK(cmj_w.size() == PublicStaticCommitment::exact_wire_bytes(tier, reg_enum));
        ARCHZKP_CHECK(lk_w.size() == ReplicaLinkProof::exact_wire_bytes(
                                         tier, parsed_cm0.max_openings, lk_res.replica_cm.max_openings, reg));

        BinaryReader cmj_r(cmj_w.data()), lk_r(lk_w.data());
        const auto parsed_cmj = PublicStaticCommitment::deserialize(cmj_r);
        const auto parsed_lk = ReplicaLinkProof::deserialize(
            lk_r, tier, parsed_cm0.max_openings, parsed_cmj.max_openings, reg);
        ARCHZKP_CHECK(cmj_r.eof() && lk_r.eof());
        ARCHZKP_CHECK(verify_replica_link(verified_m_dig, parsed_cm0, parsed_cmj, parsed_lk, reg) ==
                      lk_res.replica_digest);
    }

    // 2. CPU-only vs GPU consuming parity + negative consuming checks (0 quota burned on pre-flight fail!)
    {
        const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
        const std::string mv_cpu = tmp.sub("mv_cpu");
        const std::string rv_cpu = tmp.sub("rv_cpu");
        StaticModelBundle cpu_su_m = good_model;
        const auto su_cpu = prove_setup_consuming(
            std::move(cpu_su_m), tok, mv_cpu, /*max_replica_links=*/2ULL, reg,
            make_det_seed(245), make_det_seed(246), /*prefer_cuda=*/false);
        ARCHZKP_CHECK(cpu_su_m.W_packed.empty());
        const Digest256 dig_cpu = verify_setup(su_cpu.master_cm, tok, su_cpu.proof, reg);
        ARCHZKP_CHECK(dig_cpu == su_cpu.master_digest);

        // Mutated model passed to prove_replica_link_consuming must reject AND burn 0 master quota!
        {
            StaticModelBundle mut = good_model;
            const size_t off = static_cast<size_t>(1U) * mut.tier.D * mut.tier.D * 3ULL;
            const int32_t old_w = unpack_i24_3bytes(mut.W_packed.data() + off);
            pack_int20((old_w == INT20_MAX) ? (old_w - 1) : (old_w + 1), mut.W_packed.data() + off);
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_replica_link_consuming(
                    std::move(mut), su_cpu.master_cm, mv_cpu, tmp.sub("rv_mut_fail"), 4ULL, reg,
                    make_det_seed(247), make_det_seed(248), prefer_cuda);
            }));
            ARCHZKP_CHECK(ModelVault(mv_cpu).used_queries() == 0ULL);
        }

        // Invalid int20 weight passed to prove_setup_consuming must reject!
        {
            StaticModelBundle bad_w = good_model;
            const size_t off = static_cast<size_t>(1U) * bad_w.tier.D * bad_w.tier.D * 3ULL;
            pack_int20(static_cast<int32_t>(INT20_MAX + 1LL), bad_w.W_packed.data() + off);
            ARCHZKP_CHECK(expect_throws([&]() {
                (void)prove_setup_consuming(
                    std::move(bad_w), tok, tmp.sub("mv_bad_i20"), 2ULL, reg,
                    make_det_seed(249), make_det_seed(250), prefer_cuda);
            }));
        }

        // Valid CPU-only consuming link
        StaticModelBundle cpu_lk_m = good_model;
        const auto lk_cpu = prove_replica_link_consuming(
            std::move(cpu_lk_m), su_cpu.master_cm, mv_cpu, rv_cpu, 4ULL, reg,
            make_det_seed(251), make_det_seed(252), /*prefer_cuda=*/false);
        ARCHZKP_CHECK(cpu_lk_m.W_packed.empty());
        ARCHZKP_CHECK(verify_replica_link(dig_cpu, su_cpu.master_cm, lk_cpu.replica_cm, lk_cpu.proof, reg) ==
                      lk_cpu.replica_digest);
    }

    std::cout << "[PASS] Test 8: Consuming APIs (prove_setup_consuming / prove_replica_link_consuming "
                 "early W_packed release, all 3 regimes, CPU/GPU parity, 0-quota pre-flight rejection)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool prefer_cuda = true;
        uint32_t prod_pow_bits = 12U;
        std::string tiny_tok_path;
        std::string tiny_llama_path;
        std::string tiny_qwen2_path;
        std::string tiny_qwen3_path;
        std::string small_tok_path;
        std::string small_model_path;

        for (int i = 1; i < argc; ++i) {
            const std::string a(argv[i]);
            if (a == "--cpu-only") prefer_cuda = false;
            else if (a == "--prod-pow" && i + 1 < argc) prod_pow_bits = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--tiny-tok" && i + 1 < argc) tiny_tok_path = argv[++i];
            else if (a == "--tiny-llama" && i + 1 < argc) tiny_llama_path = argv[++i];
            else if (a == "--tiny-qwen2" && i + 1 < argc) tiny_qwen2_path = argv[++i];
            else if (a == "--tiny-qwen3" && i + 1 < argc) tiny_qwen3_path = argv[++i];
            else if (a == "--small-tok" && i + 1 < argc) small_tok_path = argv[++i];
            else if (a == "--small-model" && i + 1 < argc) small_model_path = argv[++i];
        }

        std::cout << "=== Milestone M4 Setup & Link Proof Verification Suite ===\n";

        test_tokenizer_and_commitment_wire();

        // Build 3 genuinely heterogeneous built-in TINY models (Mini-Llama, Mini-Qwen2, Mini-Qwen3)
        const auto tiny_tok = make_tokenizer(32U, 16U);
        std::vector<std::pair<std::string, StaticModelBundle>> tiny_models;
        tiny_models.emplace_back("Mini-Llama", build_heterogeneous_model("TINY", tiny_tok, 0, 1001ULL));
        tiny_models.emplace_back("Mini-Qwen2", build_heterogeneous_model("TINY", tiny_tok, 1, 2002ULL));
        tiny_models.emplace_back("Mini-Qwen3", build_heterogeneous_model("TINY", tiny_tok, 2, 3003ULL));
        test_fused_weight_validation_and_owner(tiny_models[0].second, tiny_tok);
        test_checked_static_cache_reads(512);
        test_checked_static_cache_reads(1U << 16);

        // Positive heterogeneous byte-identical hiding test under JOHNSON_OOD, CA_D2, and STRICT_D3
        test_heterogeneous_tiny_hiding_and_link(
            RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD), "TINY_JOHNSON_fast", tiny_models, tiny_tok, prefer_cuda);
        test_heterogeneous_tiny_hiding_and_link(
            RegimeParams::make_fast_test(SecurityRegime::CA_D2), "TINY_CA_fast", tiny_models, tiny_tok, prefer_cuda);
        test_heterogeneous_tiny_hiding_and_link(
            RegimeParams::make_fast_test(SecurityRegime::STRICT_D3), "TINY_D3_fast", tiny_models, tiny_tok, prefer_cuda);

        // Positive SMALL tier test (built-in SMALL model)
        {
            const auto small_tok = make_tokenizer(128U, 16U);
            std::vector<std::pair<std::string, StaticModelBundle>> small_models;
            small_models.emplace_back("SMALL-Builtin-Qwen3", build_heterogeneous_model("SMALL", small_tok, 2, 4004ULL));
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD), "SMALL_JOHNSON_fast", small_models, small_tok, prefer_cuda);
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_fast_test(SecurityRegime::CA_D2), "SMALL_CA_fast", small_models, small_tok, prefer_cuda);
        }

        // Negative setup + link + quota exhaustion tests
        test_negative_setup_and_tamper_rejection(tiny_models[0].second, tiny_tok, prefer_cuda);
        test_negative_link_mutation_and_quota(tiny_models[0].second, tiny_tok, prefer_cuda);
        test_audit_m4_regressions(tiny_models[0].second, tiny_tok, prefer_cuda);
        test_consuming_setup_link_and_gpu_parity(tiny_models[0].second, tiny_tok, prefer_cuda);

        // Production 128-bit regime tests (JOHNSON_OOD + CA_D2)
        {
            std::vector<std::pair<std::string, StaticModelBundle>> single_prod;
            single_prod.emplace_back("Mini-Llama-128b", tiny_models[0].second);
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, prod_pow_bits),
                "TINY_JOHNSON_128b", single_prod, tiny_tok, prefer_cuda);
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_production(SecurityRegime::CA_D2, prod_pow_bits),
                "TINY_CA_128b", single_prod, tiny_tok, prefer_cuda);
        }

        // Optional external compiled models (real compile_hf_model.py Mini-Llama/Qwen2/Qwen3 & stories260K!)
        if (!tiny_tok_path.empty() && !tiny_llama_path.empty() && !tiny_qwen2_path.empty() && !tiny_qwen3_path.empty()) {
            const auto ext_tok = TokenizerSpec::load_from_file(tiny_tok_path);
            std::vector<std::pair<std::string, StaticModelBundle>> ext_tiny;
            ext_tiny.emplace_back("Compiled-Mini-Llama", StaticModelBundle::load_from_file(tiny_llama_path));
            ext_tiny.emplace_back("Compiled-Mini-Qwen2", StaticModelBundle::load_from_file(tiny_qwen2_path));
            ext_tiny.emplace_back("Compiled-Mini-Qwen3", StaticModelBundle::load_from_file(tiny_qwen3_path));
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_production(SecurityRegime::CA_D2, prod_pow_bits),
                "Compiled_TINY_CA_128b", ext_tiny, ext_tok, prefer_cuda);
        }

        if (!small_tok_path.empty() && !small_model_path.empty()) {
            const auto ext_stok = TokenizerSpec::load_from_file(small_tok_path);
            std::vector<std::pair<std::string, StaticModelBundle>> ext_small;
            ext_small.emplace_back("stories260K", StaticModelBundle::load_from_file(small_model_path));
            test_heterogeneous_tiny_hiding_and_link(
                RegimeParams::make_production(SecurityRegime::CA_D2, prod_pow_bits),
                "stories260K_SMALL_CA_128b", ext_small, ext_stok, prefer_cuda);
        }

        std::cout << "[ALL PASS] test_m4_setup_link\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_m4_setup_link: " << ex.what() << "\n";
        return 1;
    }
}
