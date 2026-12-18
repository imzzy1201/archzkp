#include "archzkp/protocol/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace archzkp {

namespace {

inline size_t inference_header_bytes(const TierConfig& tier) noexcept {
    return 8ULL                                  // AZKPIN03 magic
           + 4ULL + std::strlen(PROTOCOL_VERSION) // protocol_version
           + 4ULL + tier.tier_id.size()          // tier_id
           + 1ULL                                // regime
           + 4ULL                                // pow_bits
           + 8ULL                                // replica_max_openings
           + 4ULL                                // B_V
           + 4ULL                                // prompt_len
           + 4ULL;                               // response_len
}

inline size_t batch_inference_header_bytes(const TierConfig& tier,
                                           uint32_t batch_size,
                                           bool has_bridge_static_ood) noexcept {
    return 8ULL                                  // AZKPBT03 magic
           + 4ULL + std::strlen(PROTOCOL_VERSION) // protocol_version
           + 4ULL + tier.tier_id.size()          // tier_id
           + 1ULL                                // regime
           + 4ULL                                // pow_bits
           + 8ULL                                // replica_max_openings
           + 4ULL                                // B_V
           + 4ULL                                // batch_size
           + 8ULL * static_cast<size_t>(batch_size)  // req_dims[0..B-1] (prompt_len, response_len)
           + 32ULL                               // t_bridge_root
           + (has_bridge_static_ood ? 24ULL : 0ULL)  // t_bridge_static_ood[0] iff num_ood_samples > 0
           + 32ULL;                              // stage_b_mask_root
}

void absorb_inference_public_statement(Transcript& tr,
                                       const TierConfig& tier,
                                       const PublicStaticCommitment& replica_cm,
                                       const Digest256& expected_replica_digest,
                                       const TokenizerSpec& tok,
                                       const std::vector<uint32_t>& prompt,
                                       const std::vector<uint32_t>& response,
                                       uint32_t max_new_tokens,
                                       const SessionDims& sdims,
                                       const Digest256& client_nonce,
                                       const RegimeParams& regime) {
    const std::string ver(PROTOCOL_VERSION);
    tr.absorb_bytes("in/ver",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(ver.data()), ver.size()));
    tr.absorb_bytes("in/tier",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tier.tier_id.data()),
                                             tier.tier_id.size()));
    tr.absorb_u64("in/regime", static_cast<uint64_t>(regime.regime));
    tr.absorb_u64("in/pow_bits", regime.pow_bits);
    tr.absorb_u64("in/q_pcs", regime.q_pcs);
    tr.absorb_u64("in/online_rs_rate_inv", regime.online_rs_rate_inv);
    tr.absorb_u64("in/online_q_pcs", regime.online_q_pcs);
    tr.absorb_u64("in/num_ood_samples", regime.num_ood_samples);
    tr.absorb_u64("in/replica_max_openings", replica_cm.max_openings);

    // Bind authenticated public tokenizer parameters
    tr.absorb_u64("in/tok/V_tok", tok.V_tok);
    tr.absorb_u64("in/tok/D", tok.D);
    tr.absorb_u64("in/tok/B_tok", tok.B_tok);
    tr.absorb_u64("in/tok/B_V", tok.B_V);
    tr.absorb_u64("in/tok/V_pad", tok.V_pad);
    tr.absorb_digest("in/tok/digest", tok.tokenizer_digest);

    // Bind replica commitment & expected replica digest
    replica_cm.absorb_into(tr, "in/replica_cm");
    tr.absorb_digest("in/expected_replica_digest", expected_replica_digest);

    // Bind session dimensions, prompt, response, max_new_tokens & fresh 32B client_nonce
    tr.absorb_u64("in/prompt_len", prompt.size());
    tr.absorb_u64("in/response_len", response.size());
    tr.absorb_u64("in/max_new_tokens", max_new_tokens);
    tr.absorb_u64("in/T", sdims.T);
    tr.absorb_u64("in/K_pad", sdims.K_pad);

    std::vector<uint8_t> prompt_le(prompt.size() * 4ULL);
    for (size_t i = 0; i < prompt.size(); ++i) {
        const uint32_t v = prompt[i];
        prompt_le[4 * i + 0] = static_cast<uint8_t>(v & 0xFFU);
        prompt_le[4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        prompt_le[4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        prompt_le[4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    }
    tr.absorb_bytes("in/prompt", prompt_le);

    std::vector<uint8_t> resp_le(response.size() * 4ULL);
    for (size_t i = 0; i < response.size(); ++i) {
        const uint32_t v = response[i];
        resp_le[4 * i + 0] = static_cast<uint8_t>(v & 0xFFU);
        resp_le[4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        resp_le[4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        resp_le[4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    }
    tr.absorb_bytes("in/response", resp_le);
    tr.absorb_digest("in/client_nonce", client_nonce);
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

Seed256 derive_hedged_online_seed(const Seed256& caller_seed,
                                  std::string_view tag,
                                  const Seed256& vault_prf_seed,
                                  const Digest256& replica_root,
                                  uint64_t query_idx,
                                  const Digest256& client_nonce,
                                  const Digest256& tr_state) {
    BinaryWriter w;
    w.reserve(tag.size() + 32ULL + 32ULL + 8ULL + 32ULL + 32ULL);
    w.write_bytes(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tag.data()), tag.size()));
    w.write_bytes(vault_prf_seed);
    w.write_bytes(replica_root);
    w.write_u64_le(query_idx);
    w.write_bytes(client_nonce);
    w.write_bytes(tr_state);
    return blake3_256_keyed(caller_seed, w.data());
}

Seed256 derive_hedged_batch_seed(const Seed256& caller_seed,
                                 std::string_view tag,
                                 const Seed256& vault_prf_seed,
                                 const Seed256& os_hedge,
                                 const Digest256& replica_root,
                                 uint64_t query_idx,
                                 const Digest256& ctx_digest,
                                 uint64_t sub_idx) {
    BinaryWriter w;
    w.reserve(tag.size() + 32ULL + 32ULL + 32ULL + 8ULL + 32ULL + 8ULL);
    w.write_bytes(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tag.data()), tag.size()));
    w.write_bytes(vault_prf_seed);
    w.write_bytes(os_hedge);
    w.write_bytes(replica_root);
    w.write_u64_le(query_idx);
    w.write_bytes(ctx_digest);
    w.write_u64_le(sub_idx);
    return blake3_256_keyed(caller_seed, w.data());
}

std::vector<ExtField> corner_point_protocol(uint64_t idx, uint32_t log2_len) {
    ARCHZKP_CHECK(log2_len < 64U && idx < (1ULL << log2_len));
    std::vector<ExtField> pt(log2_len);
    for (uint32_t r = 0U; r < log2_len; ++r) {
        pt[r] = (((idx >> r) & 1ULL) != 0ULL) ? ExtField::one() : ExtField::zero();
    }
    return pt;
}

void absorb_batch_inference_public_statement(Transcript& tr,
                                             const TierConfig& tier,
                                             const PublicStaticCommitment& replica_cm,
                                             const Digest256& expected_replica_digest,
                                             const TokenizerSpec& tok,
                                             std::span<const BatchRequestSpec> requests,
                                             std::span<const SessionDims> batch_sdims,
                                             const RegimeParams& regime) {
    ARCHZKP_CHECK(requests.size() == batch_sdims.size());
    const std::string ver(PROTOCOL_VERSION);
    tr.absorb_bytes("bt/ver",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(ver.data()), ver.size()));
    tr.absorb_bytes("bt/tier",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tier.tier_id.data()),
                                             tier.tier_id.size()));
    tr.absorb_u64("bt/regime", static_cast<uint64_t>(regime.regime));
    tr.absorb_u64("bt/pow_bits", regime.pow_bits);
    tr.absorb_u64("bt/q_pcs", regime.q_pcs);
    tr.absorb_u64("bt/online_rs_rate_inv", regime.online_rs_rate_inv);
    tr.absorb_u64("bt/online_q_pcs", regime.online_q_pcs);
    tr.absorb_u64("bt/num_ood_samples", regime.num_ood_samples);
    tr.absorb_u64("bt/replica_max_openings", replica_cm.max_openings);

    tr.absorb_u64("bt/tok/V_tok", tok.V_tok);
    tr.absorb_u64("bt/tok/D", tok.D);
    tr.absorb_u64("bt/tok/B_tok", tok.B_tok);
    tr.absorb_u64("bt/tok/B_V", tok.B_V);
    tr.absorb_u64("bt/tok/V_pad", tok.V_pad);
    tr.absorb_digest("bt/tok/digest", tok.tokenizer_digest);

    replica_cm.absorb_into(tr, "bt/replica_cm");
    tr.absorb_digest("bt/expected_replica_digest", expected_replica_digest);

    tr.absorb_u64("bt/batch_size", requests.size());
    std::vector<uint8_t> buf_le;
    for (size_t b = 0; b < requests.size(); ++b) {
        const auto& req = requests[b];
        const auto& sd = batch_sdims[b];
        const std::string pfx = "bt/r" + std::to_string(b);
        tr.absorb_u64(pfx + "/prompt_len", req.prompt.size());
        tr.absorb_u64(pfx + "/response_len", req.response.size());
        tr.absorb_u64(pfx + "/max_new_tokens", req.max_new_tokens);
        tr.absorb_u64(pfx + "/T", sd.T);
        tr.absorb_u64(pfx + "/K_pad", sd.K_pad);

        buf_le.resize(req.prompt.size() * 4ULL);
        for (size_t i = 0; i < req.prompt.size(); ++i) {
            const uint32_t v = req.prompt[i];
            buf_le[4 * i + 0] = static_cast<uint8_t>(v & 0xFFU);
            buf_le[4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
            buf_le[4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
            buf_le[4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
        }
        tr.absorb_bytes(pfx + "/prompt", buf_le);

        buf_le.resize(req.response.size() * 4ULL);
        for (size_t i = 0; i < req.response.size(); ++i) {
            const uint32_t v = req.response[i];
            buf_le[4 * i + 0] = static_cast<uint8_t>(v & 0xFFU);
            buf_le[4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
            buf_le[4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
            buf_le[4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
        }
        tr.absorb_bytes(pfx + "/response", buf_le);
        tr.absorb_digest(pfx + "/client_nonce", req.client_nonce);
    }
}

void absorb_batch_inference_roots(Transcript& tr,
                                  const JointMatrixLayout& bridge_layout,
                                  const Digest256& t_bridge_root,
                                  std::span<const ExtField> t_bridge_static_ood,
                                  const JointMatrixLayout& stage_b_mask_layout,
                                  const Digest256& stage_b_mask_root) {
    bridge_layout.absorb_into(tr, "bt/bridge");
    tr.absorb_digest("bt/t_bridge_root", t_bridge_root);
    if (bridge_layout.has_static_ood_anchor) {
        ARCHZKP_CHECK(t_bridge_static_ood.size() == static_cast<size_t>(bridge_layout.m_rows));
        tr.absorb_ext_vec("bt/t_bridge_static_ood", t_bridge_static_ood);
    } else {
        ARCHZKP_CHECK(t_bridge_static_ood.empty());
    }
    stage_b_mask_layout.absorb_into(tr, "bt/sb_mask");
    tr.absorb_digest("bt/stage_b_mask_root", stage_b_mask_root);
}

size_t measure_zc_wire_bytes(const ZeroCheckProof& p) {
    ARCHZKP_CHECK(p.round_scalars.size() == static_cast<size_t>(p.num_vars) * static_cast<size_t>(p.degree));
    ARCHZKP_CHECK(p.y_coeffs.size() == static_cast<size_t>(p.priv_degree));
    ARCHZKP_CHECK(p.end_values.size() == static_cast<size_t>(p.num_end_values));
    return 24ULL * (1ULL + p.round_scalars.size() + p.y_coeffs.size() + p.end_values.size());
}

size_t measure_gkr_tree_wire_bytes(const GkrTreeProof& t) {
    ARCHZKP_CHECK(t.layer_proofs.size() == t.log2_size);
    size_t total = 0ULL;
    for (const auto& lp : t.layer_proofs) {
        total += measure_zc_wire_bytes(lp);
    }
    return total;
}

size_t measure_logup_gkr_wire_bytes(const LogUpGkrProof& lp) {
    size_t total = 24ULL;  // z_nz
    for (const auto& mg : lp.root_merge_gates) total += measure_zc_wire_bytes(mg);
    total += measure_zc_wire_bytes(lp.root_zero_gate);
    total += measure_zc_wire_bytes(lp.root_nonzero_gate);
    for (const auto& qt : lp.query_trees) total += measure_gkr_tree_wire_bytes(qt);
    total += measure_gkr_tree_wire_bytes(lp.table_tree);
    return total;
}

size_t measure_cap_merkle_wire_bytes(const CapMerkleOpening& m) {
    const uint32_t h = CapMerkleOpening::effective_cap_depth(m.tree_depth, m.cap_depth);
    ARCHZKP_CHECK(m.cap_nodes.size() == (size_t(1) << h));
    const size_t q = m.col_salts.size();
    const size_t steps = static_cast<size_t>(m.tree_depth - h);
    ARCHZKP_CHECK(m.sibling_hashes.size() == q * steps);
    return m.cap_nodes.size() * 32ULL + q * 16ULL + m.sibling_hashes.size() * 32ULL;
}

size_t measure_row_merge_wire_bytes(const RowMergeSumCheckProof& rm) noexcept {
    size_t total = rm.has_row_sum_shown ? 24ULL : 0ULL;
    if (!rm.round_evals.empty()) {
        if (rm.is_masked) total += 24ULL;
        total += rm.round_evals.size() * 48ULL;
    }
    return total;
}

size_t measure_cs_round_wire_bytes(const CodeSwitchRoundProof& rd) {
    ARCHZKP_CHECK(rd.fold_sc_evals.size() == rd.log2_fold);
    return 32ULL + rd.fold_sc_evals.size() * 48ULL + 24ULL +
           measure_cap_merkle_wire_bytes(rd.merkle) +
           rd.opened_cols.size() * 24ULL;
}

size_t measure_tree_opening_wire_bytes(const TreeOpeningProof& tp) {
    size_t total = measure_row_merge_wire_bytes(tp.row_merge_sc);
    total += 32ULL;  // b0_root
    total += tp.b0_static_ood.size() * 24ULL;
    if (tp.has_explicit_v0) total += 24ULL;
    total += tp.ood_evals.size() * 24ULL;
    for (const auto& rd : tp.rounds) total += measure_cs_round_wire_bytes(rd);
    total += tp.base_poly.size() * 24ULL;
    total += measure_cap_merkle_wire_bytes(tp.master_merkle);
    total += tp.master_opened_fp.size() * 8ULL;
    total += tp.master_opened_ext.size() * 24ULL;
    total += tp.master_opened_periodic.size() * 24ULL;
    total += measure_cap_merkle_wire_bytes(tp.b0_merkle);
    total += tp.b0_opened.size() * 24ULL;
    total += tp.b1_opened.size() * 24ULL;
    return total;
}

size_t measure_pcs_proof_wire_bytes(const BatSigmaPcsProof& pcs) {
    size_t total = 24ULL + pcs.m_blind.size() * 24ULL + 8ULL;
    for (const auto& tp : pcs.tree_proofs) total += measure_tree_opening_wire_bytes(tp);
    return total;
}

size_t measure_inference_proof_wire_bytes(const InferenceProof& proof) {
    const auto& pp = proof.pools_proof;
    ARCHZKP_CHECK(pp.zc_proofs.size() == NUM_ONLINE_ZEROCHECKS);
    ARCHZKP_CHECK(pp.logup_proofs.size() == NUM_ONLINE_LOGUPS);

    size_t total = 8ULL                                  // AZKP_INFER_MAGIC
                   + 4ULL + proof.protocol_version.size()
                   + 4ULL + proof.tier_id.size()
                   + 1ULL                                // regime
                   + 4ULL                                // pow_bits
                   + 8ULL                                // replica_max_openings
                   + 4ULL                                // B_V
                   + 4ULL                                // prompt_len
                   + 4ULL;                               // response_len

    total += 3ULL * 32ULL + 2ULL * 24ULL;                // tree1/2/3 roots + 2 masked bridge scalars
    for (const auto& zp : pp.zc_proofs) total += measure_zc_wire_bytes(zp);
    for (const auto& lp : pp.logup_proofs) total += measure_logup_gkr_wire_bytes(lp);
    total += measure_logup_gkr_wire_bytes(pp.lu_fn_proof.pushforward_gkr);
    total += measure_zc_wire_bytes(pp.lu_fn_proof.eval_sc_proof);
    total += measure_zc_wire_bytes(pp.tree1_jagged_proof.dense_sc_proof);
    total += measure_pcs_proof_wire_bytes(pp.pcs_proof);
    return total;
}

size_t measure_batch_inference_proof_wire_bytes(const BatchInferenceProof& proof) {
    ARCHZKP_CHECK(proof.batch_size >= 1U && proof.batch_size <= MAX_BATCH_INFER_SIZE);
    ARCHZKP_CHECK(proof.req_dims.size() == proof.batch_size);
    ARCHZKP_CHECK(proof.stage_a.size() == proof.batch_size);
    const size_t expected_bridge_ood = (proof.regime == SecurityRegime::JOHNSON_OOD) ? 1ULL : 0ULL;
    ARCHZKP_CHECK(proof.t_bridge_static_ood.size() == expected_bridge_ood);

    size_t total = 8ULL                                  // AZKP_BATCH_INFER_MAGIC
                   + 4ULL + proof.protocol_version.size()
                   + 4ULL + proof.tier_id.size()
                   + 1ULL                                // regime
                   + 4ULL                                // pow_bits
                   + 8ULL                                // replica_max_openings
                   + 4ULL                                // B_V
                   + 4ULL                                // batch_size
                   + 8ULL * proof.req_dims.size()        // req_dims[0..B-1]
                   + 32ULL                               // t_bridge_root
                   + proof.t_bridge_static_ood.size() * 24ULL  // t_bridge_static_ood
                   + 32ULL;                              // stage_b_mask_root

    for (const auto& sa : proof.stage_a) {
        ARCHZKP_CHECK(sa.zc_proofs.size() == NUM_ONLINE_ZEROCHECKS);
        ARCHZKP_CHECK(sa.logup_proofs.size() == NUM_ONLINE_LOGUPS);
        total += 3ULL * 32ULL + 2ULL * 24ULL;
        for (const auto& zp : sa.zc_proofs) total += measure_zc_wire_bytes(zp);
        for (const auto& lp : sa.logup_proofs) total += measure_logup_gkr_wire_bytes(lp);
        total += measure_logup_gkr_wire_bytes(sa.lu_fn_proof.pushforward_gkr);
        total += measure_zc_wire_bytes(sa.lu_fn_proof.eval_sc_proof);
        total += measure_zc_wire_bytes(sa.tree1_jagged_proof.dense_sc_proof);
        total += 24ULL;                                  // shown_0
        total += measure_pcs_proof_wire_bytes(sa.online_pcs_proof);
    }
    total += measure_pcs_proof_wire_bytes(proof.stage_b_pcs_proof);
    return total;
}

}  // namespace

bool detail::cuda_vm_fits_free_vram(const StaticModelBundle& model, uint32_t max_seq_len) noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    // Account for d_W_packed + d_X + resident d_acc_lin_cache (resident when <= 4 GiB, streamed with 0 B above) + 2 GiB staging/norm scratch.
    constexpr uint64_t kScratchBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxAccLinBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    const uint64_t eff_len = std::max<uint64_t>(2ULL, std::min<uint64_t>(max_seq_len, model.tier.T_max));
    const uint64_t w_bytes = static_cast<uint64_t>(model.w_packed_bytes());
    const uint64_t s_rows = static_cast<uint64_t>(model.tier.S_cap) + 1ULL;
    const uint64_t row_bytes = eff_len * static_cast<uint64_t>(model.tier.D) * 4ULL;
    if (row_bytes > 0ULL && s_rows > (std::numeric_limits<uint64_t>::max() / row_bytes)) {
        return false;
    }
    const uint64_t x_bytes = s_rows * row_bytes;
    const uint64_t lin_row_bytes = eff_len * static_cast<uint64_t>(model.tier.D) * 8ULL;
    const uint64_t acc_bytes =
        (lin_row_bytes > 0ULL && static_cast<uint64_t>(model.tier.N_lin) <= (kMaxAccLinBytes / lin_row_bytes))
            ? (static_cast<uint64_t>(model.tier.N_lin) * lin_row_bytes)
            : 0ULL;
    if (w_bytes > std::numeric_limits<uint64_t>::max() - x_bytes) {
        return false;
    }
    const uint64_t wx_bytes = w_bytes + x_bytes;
    if (wx_bytes > std::numeric_limits<uint64_t>::max() - acc_bytes) {
        return false;
    }
    const uint64_t base_bytes = wx_bytes + acc_bytes;
    if (base_bytes > std::numeric_limits<uint64_t>::max() - kScratchBytes) {
        return false;
    }
    const uint64_t req_vram = base_bytes + kScratchBytes;
    // CudaVmEngine allocates via raw cudaMalloc, whereas cuda_query_free_vram_bytes()
    // includes pcs_gpu_arena free-list blocks; flush pcs_gpu_arena first so free VRAM
    // reflects bytes actually available to raw cudaMalloc, and flush again after IOP/Pools
    // scratch teardown (which may return compact-decode DeviceBufs to pcs_gpu_arena).
    release_gpu_arena();
    if (cuda::cuda_query_free_vram_bytes() >= req_vram) return true;
    cuda::cuda_iop_release_device_scratch();
    cuda::cuda_pools_release_device_scratch();
    release_gpu_arena();
    return cuda::cuda_query_free_vram_bytes() >= req_vram;
#else
    (void)model;
    (void)max_seq_len;
    return false;
#endif
}

bool constant_time_digest_eq(const Digest256& a, const Digest256& b) noexcept {
    uint8_t diff = 0U;
    for (size_t i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0U;
}

Digest256 hex_to_digest256(const std::string& hex) {
    std::string clean = hex;
    if (clean.size() >= 2 && clean[0] == '0' && (clean[1] == 'x' || clean[1] == 'X')) {
        clean = clean.substr(2);
    }
    if (clean.size() != 64U) {
        throw std::invalid_argument("Expected 64-character hex string for 32-byte digest/nonce");
    }
    Digest256 out{};
    for (size_t i = 0; i < 32; ++i) {
        const int hi = hex_nibble(clean[2 * i]);
        const int lo = hex_nibble(clean[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            throw std::invalid_argument("Invalid hex character in 32-byte digest/nonce");
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return out;
}

void set_prover_gpu_arena_enabled(bool enabled) noexcept {
    set_gpu_arena_enabled(enabled);
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::cuda_set_iop_arena_enabled(enabled);
    cuda::cuda_set_pools_arena_enabled(enabled);
#endif
}

bool is_prover_gpu_arena_enabled() noexcept {
    bool enabled = is_gpu_arena_enabled();
#if defined(ARCHZKP_CUDA_ENABLED)
    enabled = enabled && cuda::cuda_is_iop_arena_enabled() && cuda::cuda_is_pools_arena_enabled();
#endif
    return enabled;
}

void release_prover_gpu_arena() noexcept {
    release_gpu_arena();
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::cuda_release_iop_arena();
    cuda::cuda_release_pools_arena();
#endif
}

// ============================================================================
// Symbolic Architecture-Hiding Wire-Byte Manifest
// ============================================================================

size_t compute_symbolic_cm_bytes(const TierConfig& tier, SecurityRegime regime) {
    return PublicStaticCommitment::exact_wire_bytes(tier, regime);
}

size_t compute_symbolic_setup_bytes(const TierConfig& tier,
                                    uint64_t master_max_openings,
                                    const RegimeParams& regime) {
    return SetupProof::exact_wire_bytes(tier, master_max_openings, regime);
}

size_t compute_symbolic_link_bytes(const TierConfig& tier,
                                   uint64_t master_max_openings,
                                   uint64_t replica_max_openings,
                                   const RegimeParams& regime) {
    return ReplicaLinkProof::exact_wire_bytes(tier, master_max_openings, replica_max_openings, regime);
}

size_t compute_symbolic_inference_bytes(const TierConfig& tier,
                                        const TokenizerDims& tok_dims,
                                        const SessionDims& sdims,
                                        uint64_t replica_max_openings,
                                        const RegimeParams& regime) {
    return inference_header_bytes(tier) +
           OnlinePoolsProof::exact_wire_bytes(tier, tok_dims, sdims, replica_max_openings, regime);
}

size_t compute_symbolic_batch_inference_bytes(const TierConfig& tier,
                                              const TokenizerDims& tok_dims,
                                              std::span<const SessionDims> batch_sdims,
                                              uint64_t replica_max_openings,
                                              const RegimeParams& regime) {
    const uint32_t max_batch = max_batch_infer_size_for_regime(regime);
    if (batch_sdims.empty() || batch_sdims.size() > max_batch) {
        throw std::invalid_argument(
            "compute_symbolic_batch_inference_bytes: batch size must be in [1, " +
            std::to_string(max_batch) + "]");
    }
    const uint32_t B = static_cast<uint32_t>(batch_sdims.size());
    const auto tree0_layout = build_static_master_layout(tier, replica_max_openings, regime);
    const auto bridge_layout = build_batch_bridge_layout(B, regime);
    const auto stage_b_mask_layout = build_batch_stage_b_mask_layout(regime);

    size_t total = batch_inference_header_bytes(tier, B, bridge_layout.has_static_ood_anchor);
    for (uint32_t b = 0; b < B; ++b) {
        total += BatchStageAProof::exact_wire_bytes(
            tier, tok_dims, batch_sdims[b], replica_max_openings, bridge_layout, regime);
    }
    const std::array<JointMatrixLayout, 3> stage_b_layouts = {
        tree0_layout, bridge_layout, stage_b_mask_layout,
    };
    total += BatSigmaPcsProof::exact_wire_bytes(stage_b_layouts, regime);
    return total;
}

// ============================================================================
// InferenceProof Serialization
// ============================================================================

void InferenceProof::serialize(BinaryWriter& w) const {
    w.write_fixed_magic(AZKP_INFER_MAGIC);
    w.write_string(protocol_version);
    w.write_string(tier_id);
    w.write_u8(static_cast<uint8_t>(regime));
    w.write_u32_le(pow_bits);
    w.write_u64_le(replica_max_openings);
    w.write_u32_le(B_V);
    w.write_u32_le(prompt_len);
    w.write_u32_le(response_len);
    pools_proof.serialize(w);
}

std::vector<uint8_t> InferenceProof::to_bytes() const {
    BinaryWriter w;
    w.reserve(measure_inference_proof_wire_bytes(*this));
    serialize(w);
    return w.data();
}

InferenceProof InferenceProof::deserialize(BinaryReader& r,
                                           const TierConfig& expected_tier,
                                           const TokenizerDims& expected_tok_dims,
                                           const SessionDims& expected_sdims,
                                           uint64_t expected_replica_max_openings,
                                           const RegimeParams& expected_regime) {
    r.expect_fixed_magic(AZKP_INFER_MAGIC);
    InferenceProof prf;
    prf.protocol_version = r.read_string(256);
    if (prf.protocol_version != PROTOCOL_VERSION) {
        throw std::runtime_error("InferenceProof protocol_version mismatch: " + prf.protocol_version);
    }
    prf.tier_id = r.read_string(64);
    if (prf.tier_id != expected_tier.tier_id) {
        throw std::runtime_error("InferenceProof tier_id mismatch: " + prf.tier_id);
    }
    const uint8_t reg_u8 = r.read_u8();
    if (reg_u8 > 2U || static_cast<SecurityRegime>(reg_u8) != expected_regime.regime) {
        throw std::runtime_error("InferenceProof security regime mismatch");
    }
    prf.regime = static_cast<SecurityRegime>(reg_u8);
    prf.pow_bits = r.read_u32_le();
    if (prf.pow_bits != expected_regime.pow_bits) {
        throw std::runtime_error("InferenceProof pow_bits mismatch");
    }
    prf.replica_max_openings = r.read_u64_le();
    if (prf.replica_max_openings != expected_replica_max_openings) {
        throw std::runtime_error("InferenceProof replica_max_openings mismatch");
    }
    prf.B_V = r.read_u32_le();
    if (prf.B_V != expected_tok_dims.B_V) {
        throw std::runtime_error("InferenceProof B_V mismatch");
    }
    prf.prompt_len = r.read_u32_le();
    prf.response_len = r.read_u32_le();
    if (prf.prompt_len != expected_sdims.prompt_len || prf.response_len != expected_sdims.response_len) {
        throw std::runtime_error("InferenceProof prompt_len/response_len mismatch");
    }

    prf.pools_proof = OnlinePoolsProof::deserialize(
        r, expected_tier, expected_tok_dims, expected_sdims, expected_replica_max_openings, expected_regime);
    return prf;
}

InferenceProof InferenceProof::from_bytes(std::span<const uint8_t> bytes,
                                          const TierConfig& expected_tier,
                                          const TokenizerDims& expected_tok_dims,
                                          const SessionDims& expected_sdims,
                                          uint64_t expected_replica_max_openings,
                                          const RegimeParams& expected_regime) {
    const size_t expected_bytes = compute_symbolic_inference_bytes(
        expected_tier, expected_tok_dims, expected_sdims, expected_replica_max_openings, expected_regime);
    if (bytes.size() != expected_bytes) {
        throw std::runtime_error("InferenceProof wire byte length mismatch: got " +
                                 std::to_string(bytes.size()) + ", expected exact symbolic manifest " +
                                 std::to_string(expected_bytes));
    }
    BinaryReader r(bytes);
    auto prf = deserialize(r, expected_tier, expected_tok_dims, expected_sdims,
                           expected_replica_max_openings, expected_regime);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes at end of InferenceProof wire buffer");
    }
    return prf;
}

void InferenceProof::save_to_file(const std::string& path) const {
    BinaryWriter w;
    w.reserve(measure_inference_proof_wire_bytes(*this));
    serialize(w);
    w.save_to_file(path);
}

InferenceProof InferenceProof::load_from_file(const std::string& path,
                                              const TierConfig& expected_tier,
                                              const TokenizerDims& expected_tok_dims,
                                              const SessionDims& expected_sdims,
                                              uint64_t expected_replica_max_openings,
                                              const RegimeParams& expected_regime) {
    const size_t expected_bytes = compute_symbolic_inference_bytes(
        expected_tier, expected_tok_dims, expected_sdims, expected_replica_max_openings, expected_regime);
    const auto bytes = BinaryReader::load_file_exact(path, expected_bytes);
    return from_bytes(bytes, expected_tier, expected_tok_dims, expected_sdims,
                      expected_replica_max_openings, expected_regime);
}

// ============================================================================
// End-to-End Online Prover & Standalone CPU Verifiers
// ============================================================================

ProveInferenceResult prove_inference(const StaticModelBundle& model,
                                     const TokenizerSpec& tok,
                                     const PublicStaticCommitment& replica_cm,
                                     const std::string& replica_vault_dir,
                                     const std::vector<uint32_t>& prompt,
                                     const std::vector<uint32_t>& response,
                                     uint32_t max_new_tokens,
                                     const Digest256& client_nonce,
                                     const RegimeParams& regime,
                                     const Seed256& online_prf_seed,
                                     const Seed256& session_seed,
                                     bool prefer_cuda,
                                     const JointMasterTree* cached_static_tree,
                                     const BatchWitnessBus* precomputed_bus,
                                     BatchWitnessBus* disposable_bus_opt) {
    if (disposable_bus_opt != nullptr && disposable_bus_opt != precomputed_bus) {
        throw std::invalid_argument(
            "prove_inference: disposable_bus_opt must be null or match precomputed_bus");
    }
    // 1. Strict pre-validation (BEFORE consuming quota so invalid requests fail cleanly without wasting quota
    //    OR wait: verify replica_cm, tokenizer, online I/O, and vault integrity first!)
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::invalid_argument(
            "prove_inference: direct online proving on sealed master C_{M,0} (!is_replica) is forbidden");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::invalid_argument(
            "prove_inference: replica_cm.max_openings must be >= 2 (1 for link + >=1 for online queries)");
    }
    if (replica_cm.tier_id != model.tier.tier_id) {
        throw std::invalid_argument("prove_inference: replica_cm tier_id mismatch with model");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::invalid_argument("prove_inference: replica_cm regime/pow_bits mismatch");
    }

    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, model.tier);
    if (!constant_time_digest_eq(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
        !constant_time_digest_eq(tok.tokenizer_digest, model.tokenizer_digest)) {
        throw std::invalid_argument("prove_inference: tokenizer_digest mismatch across tok/model/replica_cm");
    }
    detail::validate_authenticated_online_io(auth_tok, prompt, response, max_new_tokens, model.tier);

    // 2. Load replica vault & verify root / metadata integrity and pre-flight quota headroom.
    const ModelVault vault(replica_vault_dir);
    const ModelVaultHeader vhdr = vault.load();
    if (vhdr.max_queries == 0ULL) {
        throw QuotaExhaustedError("prove_inference: cannot run online query on sealed master vault (max_queries == 0)");
    }
    if (vhdr.max_queries == UINT64_MAX) {
        throw std::runtime_error("prove_inference: replica vault max_queries overflow");
    }
    if (!constant_time_digest_eq(vhdr.root, replica_cm.static_master_root)) {
        throw std::runtime_error("prove_inference: replica vault root does not match replica_cm.static_master_root");
    }
    if (vhdr.tier_id != model.tier.tier_id || vhdr.regime != regime.regime || vhdr.pow_bits != regime.pow_bits) {
        throw std::runtime_error("prove_inference: replica vault metadata mismatch");
    }
    if (replica_cm.max_openings != vhdr.max_queries + 1ULL) {
        throw std::runtime_error("prove_inference: replica_cm.max_openings must equal vault max_queries + 1");
    }
    if (vault.used_queries() >= vhdr.max_queries) {
        throw QuotaExhaustedError("prove_inference: replica query quota exhausted");
    }

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);

    // Validate a supplied Tree 0 before computing the witness. Build an owned tree after
    // the VM releases its device weights, with both checks still before quota consumption.
    if (model.w_packed_empty() && (precomputed_bus == nullptr || cached_static_tree == nullptr)) {
        throw std::invalid_argument(
            "prove_inference: released weights require a precomputed witness bus and a committed static tree");
    }
    JointMasterTree owned_static_tree;
    const JointMasterTree* static_tree_ptr = cached_static_tree;
    auto validate_static_tree = [&] {
        if (!constant_time_digest_eq(static_tree_ptr->root(), replica_cm.static_master_root)) {
            throw std::runtime_error(
                "prove_inference: reconstructed/cached static tree root mismatch "
                "(check model file and --fast-test / q_pcs regime parameters)");
        }
        if (static_tree_ptr->static_ood_evals() != replica_cm.static_ood_evals) {
            throw std::runtime_error(
                "prove_inference: reconstructed/cached static tree static_ood_evals mismatch with replica_cm");
        }
    };
    if (static_tree_ptr != nullptr) validate_static_tree();

    if (model.w_packed_empty()) {
        const auto& lay = static_tree_ptr->layout();
        const size_t D = model.tier.D;
        const size_t count = static_cast<size_t>(model.tier.R_cap) * D * D;
        const bool has_weight_table = !lay.is_ext && ST_W < lay.tables.size() && lay.tables[ST_W].num_elems == count;
        if (!has_weight_table) {
            throw std::invalid_argument("prove_inference: cached static tree is missing the weight table");
        }
        const auto& table = lay.tables[ST_W];
        if (!static_tree_ptr->has_compact_source() &&
            static_tree_ptr->try_dense_fp_range(table.row_start * lay.k_data + table.col_start, count).empty()) {
            throw std::invalid_argument("prove_inference: cached static tree does not own the weights");
        }
    }

    // 4. Compute exact full BatchWitnessBus (GPU or CPU) if not supplied
    BatchWitnessBus owned_bus;
    const BatchWitnessBus* bus_ptr = precomputed_bus;
    double vm_ms = 0.0;
    if (bus_ptr == nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ran_cuda = false;
        if (prefer_cuda && cuda_vm_available()) {
            bool fits_vm = detail::cuda_vm_fits_free_vram(model, sdims.T);
            if (!fits_vm && !model.w_packed_empty() && static_tree_ptr != nullptr) {
                const_cast<JointMasterTree*>(static_tree_ptr)->release_compact_device_cache();
                fits_vm = detail::cuda_vm_fits_free_vram(model, sdims.T);
            }
            if (fits_vm) {
                auto run_gpu_vm = [&]() {
                    CudaVmEngine engine(model, tok, sdims.T);
                    const auto kmode = (model.tier.D == 128U)
                                           ? CudaLinearKernelMode::PTX_IMMA_3X3
                                           : CudaLinearKernelMode::DENSE_SCALAR;
                    owned_bus = engine.run_batch_witness(prompt, response, max_new_tokens, kmode,
                                                         /*materialize_aux_tables=*/true,
                                                         /*minimal_online_bus=*/true);
                    ran_cuda = true;
                };
                try {
                    run_gpu_vm();
                } catch (const std::exception& ex) {
                    if (std::strstr(ex.what(), "cuda") == nullptr && std::strstr(ex.what(), "CUDA") == nullptr) {
                        throw;
                    }
                    if (!model.w_packed_empty() && static_tree_ptr != nullptr) {
#if defined(ARCHZKP_CUDA_ENABLED)
                        cuda::cuda_iop_release_device_scratch();
                        cuda::cuda_pools_release_device_scratch();
#endif
                        release_gpu_arena();
                        const_cast<JointMasterTree*>(static_tree_ptr)->release_compact_device_cache();
                        if (detail::cuda_vm_fits_free_vram(model, sdims.T)) {
                            try {
                                run_gpu_vm();
                            } catch (const std::exception& ex2) {
                                if (std::strstr(ex2.what(), "cuda") == nullptr &&
                                    std::strstr(ex2.what(), "CUDA") == nullptr) {
                                    throw;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!ran_cuda) {
            owned_bus = run_batch_witness_cpu(model, tok, prompt, response, max_new_tokens, true);
        }
        const auto t1 = std::chrono::steady_clock::now();
        vm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        bus_ptr = &owned_bus;
    }
    ARCHZKP_CHECK(bus_ptr->has_aux_tables && bus_ptr->T == sdims.T && bus_ptr->K_pad == sdims.K_pad);

    if (static_tree_ptr == nullptr) {
        owned_static_tree = load_or_commit_static_master_tree(
            model, replica_cm, vhdr, replica_vault_dir, regime, prefer_cuda);
        static_tree_ptr = &owned_static_tree;
        validate_static_tree();
    }

    // 5. Atomic fsync'd quota consumption IMMEDIATELY BEFORE any online commitment or PCS opening!
    const uint64_t query_idx = vault.consume_query_quota();

    // 6. Run online 4-pool prover under DOMAIN_INFER_TRANSCRIPT with hedged per-query PRF & session seeds
    const auto p0 = std::chrono::steady_clock::now();
    const Digest256 rep_digest = replica_cm.commitment_digest();
    Transcript tr(DOMAIN_INFER_TRANSCRIPT);
    absorb_inference_public_statement(
        tr, model.tier, replica_cm, rep_digest, tok, prompt, response,
        max_new_tokens, sdims, client_nonce, regime);

    const Seed256 eff_online_prf_seed = derive_hedged_online_seed(
        online_prf_seed, "AZKP_ONLINE_PRF_HEDGE_V2",
        vhdr.prf_seed, replica_cm.static_master_root, query_idx, client_nonce, tr.state());
    const Seed256 eff_session_seed = derive_hedged_online_seed(
        session_seed, "AZKP_ONLINE_SESS_HEDGE_V2",
        vhdr.prf_seed, replica_cm.static_master_root, query_idx, client_nonce, tr.state());

    InferenceProof proof;
    proof.protocol_version = PROTOCOL_VERSION;
    proof.tier_id = model.tier.tier_id;
    proof.regime = regime.regime;
    proof.pow_bits = regime.pow_bits;
    proof.replica_max_openings = replica_cm.max_openings;
    proof.B_V = tok_dims.B_V;
    proof.prompt_len = sdims.prompt_len;
    proof.response_len = sdims.response_len;
    BatchWitnessBus* eff_disposable_bus = (precomputed_bus == nullptr) ? &owned_bus : disposable_bus_opt;
    proof.pools_proof = detail::prove_online_pools_authenticated(
        model, auth_tok, *static_tree_ptr, replica_cm, *bus_ptr, prompt, response,
        regime, eff_online_prf_seed, eff_session_seed, tr, prefer_cuda, eff_disposable_bus);

    const auto p1 = std::chrono::steady_clock::now();
    const double prove_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

    // 6. Self-check exact symbolic byte manifest match (zero-allocation byte count, avoids double serialize)!
    const size_t expected_bytes = compute_symbolic_inference_bytes(
        model.tier, tok_dims, sdims, replica_cm.max_openings, regime);
    const size_t actual_bytes = measure_inference_proof_wire_bytes(proof);
    if (actual_bytes != expected_bytes) {
        throw std::runtime_error("Internal error: serialized InferenceProof size " +
                                 std::to_string(actual_bytes) + " != symbolic manifest " +
                                 std::to_string(expected_bytes));
    }

    ProveInferenceResult res;
    res.proof = std::move(proof);
    res.query_index = query_idx;
    res.proof_bytes = actual_bytes;
    res.vm_witness_ms = vm_ms;
    res.prove_ms = prove_ms;
    return res;
}

void verify_inference(const Digest256& expected_replica_digest,
                      const PublicStaticCommitment& replica_cm,
                      const TokenizerSpec& tok,
                      const std::vector<uint32_t>& prompt,
                      const std::vector<uint32_t>& response,
                      uint32_t max_new_tokens,
                      const Digest256& client_nonce,
                      const InferenceProof& proof,
                      const RegimeParams& regime) {
    // 1. Validate commitment structure, replica-only policy & constant-time digest match
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::runtime_error(
            "Verifier: rejecting direct online query against sealed master C_{M,0} (!replica_cm.is_replica)");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::runtime_error(
            "Verifier: rejecting replica_cm with max_openings < 2");
    }
    const Digest256 actual_rep_digest = replica_cm.commitment_digest();
    if (!constant_time_digest_eq(actual_rep_digest, expected_replica_digest)) {
        throw std::runtime_error("Verifier: replica_cm commitment_digest does not match expected_replica_digest");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("Verifier: replica_cm regime/pow_bits mismatch with RegimeParams");
    }

    const TierConfig tier = TierConfig::get(replica_cm.tier_id);

    // 2. Recompute and authenticate TokenizerSpec digest ONCE & validate prompt/response/EOS/max_new_tokens
    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, tier);
    if (!constant_time_digest_eq(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
        throw std::runtime_error("Verifier: authenticated tokenizer_digest does not match replica_cm.tokenizer_digest");
    }
    detail::validate_authenticated_online_io(auth_tok, prompt, response, max_new_tokens, tier);

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);

    // 3. Validate InferenceProof metadata header matches public statement
    if (proof.protocol_version != PROTOCOL_VERSION ||
        proof.tier_id != tier.tier_id ||
        proof.regime != regime.regime ||
        proof.pow_bits != regime.pow_bits ||
        proof.replica_max_openings != replica_cm.max_openings ||
        proof.B_V != tok_dims.B_V ||
        proof.prompt_len != sdims.prompt_len ||
        proof.response_len != sdims.response_len) {
        throw std::runtime_error("Verifier: InferenceProof header metadata mismatch");
    }

    // 4. Absorb identical public statement + 32B client_nonce under DOMAIN_INFER_TRANSCRIPT
    Transcript tr(DOMAIN_INFER_TRANSCRIPT);
    absorb_inference_public_statement(
        tr, tier, replica_cm, expected_replica_digest, tok, prompt, response,
        max_new_tokens, sdims, client_nonce, regime);

    // 5. Verify all 4 pools + BusWiring + batched lookups + unified 4-tree BAT-sigma PCS
    detail::verify_online_pools_authenticated(
        replica_cm, auth_tok, prompt, response, proof.pools_proof, regime, tr, max_new_tokens);
}

Digest256 verify_inference_with_link(const Digest256& verified_master_digest,
                                     const PublicStaticCommitment& master_cm,
                                     const PublicStaticCommitment& replica_cm,
                                     const ReplicaLinkProof& link_proof,
                                     const TokenizerSpec& tok,
                                     const std::vector<uint32_t>& prompt,
                                     const std::vector<uint32_t>& response,
                                     uint32_t max_new_tokens,
                                     const Digest256& client_nonce,
                                     const InferenceProof& infer_proof,
                                     const RegimeParams& regime) {
    const Digest256 rep_digest = verify_replica_link(
        verified_master_digest, master_cm, replica_cm, link_proof, regime);
    verify_inference(rep_digest, replica_cm, tok, prompt, response,
                     max_new_tokens, client_nonce, infer_proof, regime);
    return rep_digest;
}

Digest256 verify_full_chain(const PublicStaticCommitment& master_cm,
                            const SetupProof& setup_proof,
                            const PublicStaticCommitment& replica_cm,
                            const ReplicaLinkProof& link_proof,
                            const TokenizerSpec& tok,
                            const std::vector<uint32_t>& prompt,
                            const std::vector<uint32_t>& response,
                            uint32_t max_new_tokens,
                            const Digest256& client_nonce,
                            const InferenceProof& infer_proof,
                            const RegimeParams& regime,
                            const Digest256* expected_master_digest) {
    const Digest256 m_digest = verify_setup(master_cm, tok, setup_proof, regime);
    if (expected_master_digest != nullptr && !constant_time_digest_eq(m_digest, *expected_master_digest)) {
        throw std::runtime_error("Verifier: verified master_cm digest does not match expected_master_digest");
    }
    return verify_inference_with_link(
        m_digest, master_cm, replica_cm, link_proof, tok, prompt, response,
        max_new_tokens, client_nonce, infer_proof, regime);
}

// ============================================================================
// BatchInferenceProof Serialization (AZKPBT03)
// ============================================================================

void BatchInferenceProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(batch_size >= 1U && batch_size <= MAX_BATCH_INFER_SIZE);
    ARCHZKP_CHECK(req_dims.size() == batch_size);
    ARCHZKP_CHECK(stage_a.size() == batch_size);
    const size_t expected_bridge_ood = (regime == SecurityRegime::JOHNSON_OOD) ? 1ULL : 0ULL;
    ARCHZKP_CHECK(t_bridge_static_ood.size() == expected_bridge_ood);

    w.write_fixed_magic(AZKP_BATCH_INFER_MAGIC);
    w.write_string(protocol_version);
    w.write_string(tier_id);
    w.write_u8(static_cast<uint8_t>(regime));
    w.write_u32_le(pow_bits);
    w.write_u64_le(replica_max_openings);
    w.write_u32_le(B_V);
    w.write_u32_le(batch_size);
    for (const auto& rd : req_dims) {
        w.write_u32_le(rd.prompt_len);
        w.write_u32_le(rd.response_len);
    }
    write_digest(w, t_bridge_root);
    for (const auto& e : t_bridge_static_ood) {
        write_ext_le(w, e);
    }
    write_digest(w, stage_b_mask_root);
    for (const auto& sa : stage_a) {
        sa.serialize(w);
    }
    stage_b_pcs_proof.serialize(w);
}

std::vector<uint8_t> BatchInferenceProof::to_bytes() const {
    BinaryWriter w;
    w.reserve(measure_batch_inference_proof_wire_bytes(*this));
    serialize(w);
    return w.data();
}

BatchInferenceProof BatchInferenceProof::deserialize(BinaryReader& r,
                                                     const TierConfig& expected_tier,
                                                     const TokenizerDims& expected_tok_dims,
                                                     std::span<const SessionDims> expected_batch_sdims,
                                                     uint64_t expected_replica_max_openings,
                                                     const RegimeParams& expected_regime) {
    const uint32_t max_batch = max_batch_infer_size_for_regime(expected_regime);
    if (expected_batch_sdims.empty() || expected_batch_sdims.size() > max_batch) {
        throw std::invalid_argument(
            "BatchInferenceProof::deserialize: expected_batch_sdims size must be in [1, " +
            std::to_string(max_batch) + "]");
    }
    r.expect_fixed_magic(AZKP_BATCH_INFER_MAGIC);
    BatchInferenceProof prf;
    prf.protocol_version = r.read_string(256);
    if (prf.protocol_version != PROTOCOL_VERSION) {
        throw std::runtime_error("BatchInferenceProof protocol_version mismatch: " + prf.protocol_version);
    }
    prf.tier_id = r.read_string(64);
    if (prf.tier_id != expected_tier.tier_id) {
        throw std::runtime_error("BatchInferenceProof tier_id mismatch: " + prf.tier_id);
    }
    const uint8_t reg_u8 = r.read_u8();
    if (reg_u8 > 2U || static_cast<SecurityRegime>(reg_u8) != expected_regime.regime) {
        throw std::runtime_error("BatchInferenceProof security regime mismatch");
    }
    prf.regime = static_cast<SecurityRegime>(reg_u8);
    prf.pow_bits = r.read_u32_le();
    if (prf.pow_bits != expected_regime.pow_bits) {
        throw std::runtime_error("BatchInferenceProof pow_bits mismatch");
    }
    prf.replica_max_openings = r.read_u64_le();
    if (prf.replica_max_openings != expected_replica_max_openings) {
        throw std::runtime_error("BatchInferenceProof replica_max_openings mismatch");
    }
    prf.B_V = r.read_u32_le();
    if (prf.B_V != expected_tok_dims.B_V) {
        throw std::runtime_error("BatchInferenceProof B_V mismatch");
    }
    prf.batch_size = r.read_u32_le();
    if (prf.batch_size != expected_batch_sdims.size()) {
        throw std::runtime_error("BatchInferenceProof batch_size mismatch");
    }
    prf.req_dims.resize(prf.batch_size);
    for (uint32_t b = 0; b < prf.batch_size; ++b) {
        prf.req_dims[b].prompt_len = r.read_u32_le();
        prf.req_dims[b].response_len = r.read_u32_le();
        if (prf.req_dims[b].prompt_len != expected_batch_sdims[b].prompt_len ||
            prf.req_dims[b].response_len != expected_batch_sdims[b].response_len) {
            throw std::runtime_error("BatchInferenceProof req_dims mismatch at request " + std::to_string(b));
        }
    }
    prf.t_bridge_root = read_digest(r);

    const auto tree0_layout = build_static_master_layout(expected_tier, expected_replica_max_openings, expected_regime);
    const auto bridge_layout = build_batch_bridge_layout(prf.batch_size, expected_regime);
    const auto stage_b_mask_layout = build_batch_stage_b_mask_layout(expected_regime);

    if (bridge_layout.has_static_ood_anchor) {
        prf.t_bridge_static_ood.resize(static_cast<size_t>(bridge_layout.m_rows));
        for (auto& e : prf.t_bridge_static_ood) {
            e = read_ext_canonical(r);
        }
    }
    prf.stage_b_mask_root = read_digest(r);

    prf.stage_a.resize(prf.batch_size);
    for (uint32_t b = 0; b < prf.batch_size; ++b) {
        prf.stage_a[b] = BatchStageAProof::deserialize(
            r, expected_tier, expected_tok_dims, expected_batch_sdims[b],
            expected_replica_max_openings, bridge_layout, expected_regime);
    }

    const std::array<JointMatrixLayout, 3> stage_b_layouts = {
        tree0_layout, bridge_layout, stage_b_mask_layout,
    };
    prf.stage_b_pcs_proof = BatSigmaPcsProof::deserialize(r, stage_b_layouts, expected_regime);
    return prf;
}

BatchInferenceProof BatchInferenceProof::from_bytes(std::span<const uint8_t> bytes,
                                                    const TierConfig& expected_tier,
                                                    const TokenizerDims& expected_tok_dims,
                                                    std::span<const SessionDims> expected_batch_sdims,
                                                    uint64_t expected_replica_max_openings,
                                                    const RegimeParams& expected_regime) {
    const size_t expected_bytes = compute_symbolic_batch_inference_bytes(
        expected_tier, expected_tok_dims, expected_batch_sdims, expected_replica_max_openings, expected_regime);
    if (bytes.size() != expected_bytes) {
        throw std::runtime_error("BatchInferenceProof wire byte length mismatch: got " +
                                 std::to_string(bytes.size()) + ", expected exact symbolic manifest " +
                                 std::to_string(expected_bytes));
    }
    BinaryReader r(bytes);
    auto prf = deserialize(r, expected_tier, expected_tok_dims, expected_batch_sdims,
                           expected_replica_max_openings, expected_regime);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes at end of BatchInferenceProof wire buffer");
    }
    return prf;
}

void BatchInferenceProof::save_to_file(const std::string& path) const {
    BinaryWriter w;
    w.reserve(measure_batch_inference_proof_wire_bytes(*this));
    serialize(w);
    w.save_to_file(path);
}

BatchInferenceProof BatchInferenceProof::load_from_file(const std::string& path,
                                                        const TierConfig& expected_tier,
                                                        const TokenizerDims& expected_tok_dims,
                                                        std::span<const SessionDims> expected_batch_sdims,
                                                        uint64_t expected_replica_max_openings,
                                                        const RegimeParams& expected_regime) {
    const size_t expected_bytes = compute_symbolic_batch_inference_bytes(
        expected_tier, expected_tok_dims, expected_batch_sdims, expected_replica_max_openings, expected_regime);
    const auto bytes = BinaryReader::load_file_exact(path, expected_bytes);
    return from_bytes(bytes, expected_tier, expected_tok_dims, expected_batch_sdims,
                      expected_replica_max_openings, expected_regime);
}

// ============================================================================
// Direct Batch = B Aggregated Prover & Standalone CPU Verifiers (AZKPBT03)
// ============================================================================

ProveBatchInferenceResult prove_inference_batch(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const PublicStaticCommitment& replica_cm,
    const std::string& replica_vault_dir,
    std::span<const BatchRequestSpec> requests,
    const RegimeParams& regime,
    const Seed256& online_prf_seed,
    const Seed256& session_seed,
    bool prefer_cuda,
    const JointMasterTree* cached_static_tree,
    std::span<const BatchWitnessBus> precomputed_buses,
    BatchWitnessGeneratorFn witness_gen_fn) {
    // 1. Strict pre-validation BEFORE consuming the batch's single quota unit
    const uint32_t max_batch = max_batch_infer_size_for_regime(regime);
    if (requests.empty() || requests.size() > max_batch) {
        throw std::invalid_argument(
            "prove_inference_batch: batch size must be in [1, " + std::to_string(max_batch) + "]");
    }
    const uint32_t B = static_cast<uint32_t>(requests.size());
    if (!precomputed_buses.empty() && precomputed_buses.size() != requests.size()) {
        throw std::invalid_argument("prove_inference_batch: precomputed_buses size must match requests size");
    }
    if (!precomputed_buses.empty() && static_cast<bool>(witness_gen_fn)) {
        throw std::invalid_argument(
            "prove_inference_batch: pass at most one of precomputed_buses or witness_gen_fn");
    }

    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::invalid_argument(
            "prove_inference_batch: direct online proving on sealed master C_{M,0} (!is_replica) is forbidden");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::invalid_argument(
            "prove_inference_batch: replica_cm.max_openings must be >= 2");
    }
    if (replica_cm.tier_id != model.tier.tier_id) {
        throw std::invalid_argument("prove_inference_batch: replica_cm tier_id mismatch with model");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::invalid_argument("prove_inference_batch: replica_cm regime/pow_bits mismatch");
    }

    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, model.tier);
    if (!constant_time_digest_eq(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
        !constant_time_digest_eq(tok.tokenizer_digest, model.tokenizer_digest)) {
        throw std::invalid_argument("prove_inference_batch: tokenizer_digest mismatch across tok/model/replica_cm");
    }

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    std::vector<SessionDims> batch_sdims;
    batch_sdims.reserve(B);
    for (uint32_t b = 0; b < B; ++b) {
        const auto& req = requests[b];
        detail::validate_authenticated_online_io(auth_tok, req.prompt, req.response, req.max_new_tokens, model.tier);
        const auto sd = SessionDims::compute(
            static_cast<uint32_t>(req.prompt.size()),
            static_cast<uint32_t>(req.response.size()),
            model.tier.T_max);
        if (!precomputed_buses.empty()) {
            const auto& bus = precomputed_buses[b];
            ARCHZKP_CHECK(bus.has_aux_tables && bus.T == sd.T && bus.K_pad == sd.K_pad);
        }
        batch_sdims.push_back(sd);
    }

    // 2. Load replica vault & verify root / metadata integrity and pre-flight quota headroom
    const ModelVault vault(replica_vault_dir);
    const ModelVaultHeader vhdr = vault.load();
    if (vhdr.max_queries == 0ULL) {
        throw QuotaExhaustedError(
            "prove_inference_batch: cannot run online query on sealed master vault (max_queries == 0)");
    }
    if (vhdr.max_queries == UINT64_MAX) {
        throw std::runtime_error("prove_inference_batch: replica vault max_queries overflow");
    }
    if (!constant_time_digest_eq(vhdr.root, replica_cm.static_master_root)) {
        throw std::runtime_error(
            "prove_inference_batch: replica vault root does not match replica_cm.static_master_root");
    }
    if (vhdr.tier_id != model.tier.tier_id || vhdr.regime != regime.regime || vhdr.pow_bits != regime.pow_bits) {
        throw std::runtime_error("prove_inference_batch: replica vault metadata mismatch");
    }
    if (replica_cm.max_openings != vhdr.max_queries + 1ULL) {
        throw std::runtime_error("prove_inference_batch: replica_cm.max_openings must equal vault max_queries + 1");
    }
    if (vault.used_queries() >= vhdr.max_queries) {
        throw QuotaExhaustedError("prove_inference_batch: replica query quota exhausted");
    }

    // 3. Validate or build shared Tree 0 (BEFORE consuming quota)
    if (model.w_packed_empty() &&
        (cached_static_tree == nullptr || (precomputed_buses.empty() && !static_cast<bool>(witness_gen_fn)))) {
        throw std::invalid_argument(
            "prove_inference_batch: released weights require cached_static_tree and precomputed_buses or witness_gen_fn");
    }

    JointMasterTree owned_static_tree;
    const JointMasterTree* static_tree_ptr = cached_static_tree;
    auto validate_static_tree = [&] {
        if (!constant_time_digest_eq(static_tree_ptr->root(), replica_cm.static_master_root)) {
            throw std::runtime_error(
                "prove_inference_batch: reconstructed/cached static tree root mismatch "
                "(check model file and --fast-test / q_pcs regime parameters)");
        }
        if (static_tree_ptr->static_ood_evals() != replica_cm.static_ood_evals) {
            throw std::runtime_error(
                "prove_inference_batch: reconstructed/cached static tree static_ood_evals mismatch with replica_cm");
        }
    };
    if (static_tree_ptr != nullptr) {
        validate_static_tree();
    } else {
        owned_static_tree = load_or_commit_static_master_tree(
            model, replica_cm, vhdr, replica_vault_dir, regime, prefer_cuda);
        static_tree_ptr = &owned_static_tree;
        validate_static_tree();
    }

    if (model.w_packed_empty()) {
        const auto& lay = static_tree_ptr->layout();
        const size_t D = model.tier.D;
        const size_t count = static_cast<size_t>(model.tier.R_cap) * D * D;
        const bool has_weight_table = !lay.is_ext && ST_W < lay.tables.size() && lay.tables[ST_W].num_elems == count;
        if (!has_weight_table) {
            throw std::invalid_argument("prove_inference_batch: cached static tree is missing the weight table");
        }
        const auto& table = lay.tables[ST_W];
        if (!static_tree_ptr->has_compact_source() &&
            static_tree_ptr->try_dense_fp_range(table.row_start * lay.k_data + table.col_start, count).empty()) {
            throw std::invalid_argument("prove_inference_batch: cached static tree does not own the weights");
        }
    }

    // 4. Consume 1 SINGLE atomic fsync'd quota unit for the ENTIRE Batch = B proof!
    const uint64_t query_idx = vault.consume_query_quota();

    const auto t_prove_start = std::chrono::steady_clock::now();
    const Digest256 rep_digest = replica_cm.commitment_digest();

    // 5. Header transcript (pre-commit statement) + hedged bridge/mask commitment -> batch_ctx
    Transcript tr_hdr("AZKP_BATCH_INFER_V3");
    absorb_batch_inference_public_statement(
        tr_hdr, model.tier, replica_cm, rep_digest, tok, requests, batch_sdims, regime);
    const Digest256 pre_commit_state = tr_hdr.state();
    const Seed256 os_hedge = generate_csprng_seed();

    const auto bridge_layout = build_batch_bridge_layout(B, regime);
    const auto stage_b_mask_layout = build_batch_stage_b_mask_layout(regime);

    const Seed256 bridge_mask_seed = derive_hedged_batch_seed(
        session_seed, "AZKP_BATCH_BRIDGE_MASK_V3",
        vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, pre_commit_state, 0ULL);
    const Seed256 bridge_tree_prf_seed = derive_hedged_batch_seed(
        online_prf_seed, "AZKP_BATCH_BRIDGE_TREE_PRF_V3",
        vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, pre_commit_state, 1ULL);
    const Seed256 sb_mask_tree_prf_seed = derive_hedged_batch_seed(
        online_prf_seed, "AZKP_BATCH_SB_MASK_TREE_PRF_V3",
        vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, pre_commit_state, 2ULL);

    const PrfDeriver bridge_mask_prf(bridge_mask_seed);
    std::vector<ExtField> m_bridge(static_cast<size_t>(bridge_layout.k_data), ExtField::zero());
    for (size_t i = 0; i < m_bridge.size(); ++i) {
        m_bridge[i] = bridge_mask_prf.derive_ext_blinder(0U, static_cast<uint64_t>(i));
    }

    const std::array<std::span<const ExtField>, 1> bridge_spans = {
        std::span<const ExtField>(m_bridge),
    };
    const JointMasterTree bridge_tree = JointMasterTree::commit_ext(
        bridge_layout, bridge_tree_prf_seed, bridge_spans, prefer_cuda);

    const std::array<Fp, 1> sb_zero_anchor = {Fp::zero()};
    const std::array<std::span<const Fp>, 1> sb_mask_spans = {
        std::span<const Fp>(sb_zero_anchor),
    };
    const JointMasterTree sb_mask_tree = JointMasterTree::commit_fp(
        stage_b_mask_layout, sb_mask_tree_prf_seed, sb_mask_spans, prefer_cuda);

    absorb_batch_inference_roots(
        tr_hdr, bridge_layout, bridge_tree.root(), bridge_tree.static_ood_evals(),
        stage_b_mask_layout, sb_mask_tree.root());
    tr_hdr.absorb_u64("batch_ctx", 1ULL);
    const Digest256 batch_ctx = tr_hdr.state();

    BatchInferenceProof proof;
    proof.protocol_version = PROTOCOL_VERSION;
    proof.tier_id = model.tier.tier_id;
    proof.regime = regime.regime;
    proof.pow_bits = regime.pow_bits;
    proof.replica_max_openings = replica_cm.max_openings;
    proof.B_V = tok_dims.B_V;
    proof.batch_size = B;
    proof.req_dims.resize(B);
    for (uint32_t b = 0; b < B; ++b) {
        proof.req_dims[b] = BatchReqDim{batch_sdims[b].prompt_len, batch_sdims[b].response_len};
    }
    proof.t_bridge_root = bridge_tree.root();
    proof.t_bridge_static_ood = bridge_tree.static_ood_evals();
    proof.stage_b_mask_root = sb_mask_tree.root();
    proof.stage_a.resize(B);

    // 6. Stage A: Sequential O(1)-RAM / O(1)-VRAM per-request online proving loop
    std::vector<std::vector<TableEvalClaimTerm>> all_static_terms(B);
    std::vector<Digest256> end_digs(B);
    double vm_ms_total = 0.0;
    double stage_a_ms_total = 0.0;

    for (uint32_t b = 0; b < B; ++b) {
        const auto& req = requests[b];
        const auto& sd = batch_sdims[b];

        BatchWitnessBus owned_bus;
        const BatchWitnessBus* bus_ptr = nullptr;
        BatchWitnessBus* disposable_ptr = nullptr;

        if (!precomputed_buses.empty()) {
            bus_ptr = &precomputed_buses[b];
        } else {
            const auto vm_t0 = std::chrono::steady_clock::now();
            if (static_cast<bool>(witness_gen_fn)) {
                owned_bus = witness_gen_fn(static_cast<size_t>(b));
            } else {
                bool ran_cuda = false;
                if (prefer_cuda && cuda_vm_available()) {
                    bool fits_vm = detail::cuda_vm_fits_free_vram(model, sd.T);
                    if (!fits_vm && !model.w_packed_empty() && static_tree_ptr != nullptr) {
                        const_cast<JointMasterTree*>(static_tree_ptr)->release_compact_device_cache();
                        fits_vm = detail::cuda_vm_fits_free_vram(model, sd.T);
                    }
                    if (fits_vm) {
                        auto run_gpu_vm = [&]() {
                            CudaVmEngine engine(model, tok, sd.T);
                            const auto kmode = (model.tier.D == 128U)
                                                   ? CudaLinearKernelMode::PTX_IMMA_3X3
                                                   : CudaLinearKernelMode::DENSE_SCALAR;
                            owned_bus = engine.run_batch_witness(req.prompt, req.response, req.max_new_tokens, kmode,
                                                                 /*materialize_aux_tables=*/true,
                                                                 /*minimal_online_bus=*/true);
                            ran_cuda = true;
                        };
                        try {
                            run_gpu_vm();
                        } catch (const std::exception& ex) {
                            if (std::strstr(ex.what(), "cuda") == nullptr &&
                                std::strstr(ex.what(), "CUDA") == nullptr) {
                                throw;
                            }
                            if (!model.w_packed_empty() && static_tree_ptr != nullptr) {
#if defined(ARCHZKP_CUDA_ENABLED)
                                cuda::cuda_iop_release_device_scratch();
                                cuda::cuda_pools_release_device_scratch();
#endif
                                release_gpu_arena();
                                const_cast<JointMasterTree*>(static_tree_ptr)->release_compact_device_cache();
                                if (detail::cuda_vm_fits_free_vram(model, sd.T)) {
                                    try {
                                        run_gpu_vm();
                                    } catch (const std::exception& ex2) {
                                        if (std::strstr(ex2.what(), "cuda") == nullptr &&
                                            std::strstr(ex2.what(), "CUDA") == nullptr) {
                                            throw;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (!ran_cuda) {
                    owned_bus = run_batch_witness_cpu(model, tok, req.prompt, req.response, req.max_new_tokens, true);
                }
            }
            const auto vm_t1 = std::chrono::steady_clock::now();
            vm_ms_total += std::chrono::duration<double, std::milli>(vm_t1 - vm_t0).count();
            ARCHZKP_CHECK(owned_bus.has_aux_tables && owned_bus.T == sd.T && owned_bus.K_pad == sd.K_pad);
            bus_ptr = &owned_bus;
            disposable_ptr = &owned_bus;
        }

        const auto sa_t0 = std::chrono::steady_clock::now();
        Transcript tr_b("AZKP_BATCH_STAGE_A_V3");
        tr_b.absorb_digest("bat_a/batch_ctx", batch_ctx);
        tr_b.absorb_u64("bat_a/req_idx", static_cast<uint64_t>(b));

        const Seed256 online_prf_seed_b = derive_hedged_batch_seed(
            online_prf_seed, "AZKP_BATCH_STGA_PRF_V3",
            vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, batch_ctx, static_cast<uint64_t>(b));
        const Seed256 session_seed_b = derive_hedged_batch_seed(
            session_seed, "AZKP_BATCH_STGA_SESS_V3",
            vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, batch_ctx, static_cast<uint64_t>(b));

        auto stg_out = detail::prove_online_pools_batch_stage_a(
            model, auth_tok, *static_tree_ptr, replica_cm, bridge_tree, m_bridge[b], b,
            *bus_ptr, req.prompt, req.response, regime, online_prf_seed_b, session_seed_b,
            tr_b, prefer_cuda, disposable_ptr);
        proof.stage_a[b] = std::move(stg_out.proof);
        all_static_terms[b] = std::move(stg_out.static_terms);
        end_digs[b] = stg_out.end_digest;

        const auto sa_t1 = std::chrono::steady_clock::now();
        stage_a_ms_total += std::chrono::duration<double, std::milli>(sa_t1 - sa_t0).count();
    }

    // 7. Stage B: Single shared PCS opening over (Tree 0, T_bridge, T_stage_b_mask)
    const auto sb_t0 = std::chrono::steady_clock::now();
    Transcript tr_stage_b("AZKP_BATCH_STAGE_B_V3");
    tr_stage_b.absorb_digest("bat_b/batch_ctx", batch_ctx);
    for (uint32_t b = 0; b < B; ++b) {
        tr_stage_b.absorb_ext("bat_b/shown_" + std::to_string(b), proof.stage_a[b].shown_0);
        tr_stage_b.absorb_digest("bat_b/end_" + std::to_string(b), end_digs[b]);
    }

    const Seed256 stage_b_session_seed = derive_hedged_batch_seed(
        session_seed, "AZKP_BATCH_STGB_SESS_V3",
        vhdr.prf_seed, os_hedge, replica_cm.static_master_root, query_idx, tr_stage_b.state(), 0ULL);

    ProverPcsSession stage_b_pcs(regime, stage_b_session_seed, prefer_cuda);
    ARCHZKP_CHECK(stage_b_pcs.register_tree(static_tree_ptr, &tr_stage_b) == 0U);
    ARCHZKP_CHECK(stage_b_pcs.register_tree(&bridge_tree, &tr_stage_b) == 1U);
    ARCHZKP_CHECK(stage_b_pcs.register_tree(&sb_mask_tree, &tr_stage_b) == 2U);

    const uint32_t log2_k_bridge = bridge_layout.tables[0].log2_elems;
    for (uint32_t b = 0; b < B; ++b) {
        LinearForm bridge_lf_b;
        bridge_lf_b.add_const(-proof.stage_a[b].shown_0);
        bridge_lf_b.add_table_eval(1U /*T_bridge*/, 0U, corner_point_protocol(b, log2_k_bridge), ExtField::one());
        for (const auto& tm : all_static_terms[b]) {
            bridge_lf_b.add_table_eval(0U /*Tree 0*/, tm.table_id, tm.point, tm.coeff);
        }
        stage_b_pcs.add_claim(std::move(bridge_lf_b));
    }

    proof.stage_b_pcs_proof = stage_b_pcs.finalize_and_prove(tr_stage_b);
    const auto sb_t1 = std::chrono::steady_clock::now();
    const double stage_b_ms = std::chrono::duration<double, std::milli>(sb_t1 - sb_t0).count();
    const double total_prove_ms = std::chrono::duration<double, std::milli>(sb_t1 - t_prove_start).count() - vm_ms_total;

    // 8. Self-check exact symbolic byte manifest match (0-bit architecture-hiding invariant)
    const size_t expected_bytes = compute_symbolic_batch_inference_bytes(
        model.tier, tok_dims, batch_sdims, replica_cm.max_openings, regime);
    const size_t actual_bytes = measure_batch_inference_proof_wire_bytes(proof);
    if (actual_bytes != expected_bytes) {
        throw std::runtime_error("Internal error: serialized BatchInferenceProof size " +
                                 std::to_string(actual_bytes) + " != symbolic manifest " +
                                 std::to_string(expected_bytes));
    }

    ProveBatchInferenceResult res;
    res.proof = std::move(proof);
    res.query_index = query_idx;
    res.proof_bytes = actual_bytes;
    res.vm_witness_ms = vm_ms_total;
    res.stage_a_ms = stage_a_ms_total;
    res.stage_b_ms = stage_b_ms;
    res.prove_ms = std::max(0.0, total_prove_ms);
    return res;
}

void verify_inference_batch(const Digest256& expected_replica_digest,
                            const PublicStaticCommitment& replica_cm,
                            const TokenizerSpec& tok,
                            std::span<const BatchRequestSpec> requests,
                            const BatchInferenceProof& proof,
                            const RegimeParams& regime) {
    // 1. Validate commitment structure, replica-only policy & constant-time digest match
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::runtime_error(
            "Verifier: rejecting direct batch online query against sealed master C_{M,0} (!replica_cm.is_replica)");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::runtime_error("Verifier: rejecting replica_cm with max_openings < 2");
    }
    const Digest256 actual_rep_digest = replica_cm.commitment_digest();
    if (!constant_time_digest_eq(actual_rep_digest, expected_replica_digest)) {
        throw std::runtime_error(
            "Verifier: replica_cm commitment_digest does not match expected_replica_digest");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("Verifier: replica_cm regime/pow_bits mismatch with RegimeParams");
    }
    const uint32_t max_batch = max_batch_infer_size_for_regime(regime);
    if (requests.empty() || requests.size() > max_batch) {
        throw std::runtime_error(
            "Verifier: batch requests size must be in [1, " + std::to_string(max_batch) + "]");
    }
    const uint32_t B = static_cast<uint32_t>(requests.size());
    const TierConfig tier = TierConfig::get(replica_cm.tier_id);

    // 2. Authenticate TokenizerSpec digest & validate every request's online I/O + EOS rules
    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, tier);
    if (!constant_time_digest_eq(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
        throw std::runtime_error(
            "Verifier: authenticated tokenizer_digest does not match replica_cm.tokenizer_digest");
    }
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    std::vector<SessionDims> batch_sdims;
    batch_sdims.reserve(B);
    for (uint32_t b = 0; b < B; ++b) {
        const auto& req = requests[b];
        detail::validate_authenticated_online_io(auth_tok, req.prompt, req.response, req.max_new_tokens, tier);
        batch_sdims.push_back(SessionDims::compute(
            static_cast<uint32_t>(req.prompt.size()),
            static_cast<uint32_t>(req.response.size()),
            tier.T_max));
    }

    // 3. Validate BatchInferenceProof header metadata matches public statement
    if (proof.protocol_version != PROTOCOL_VERSION ||
        proof.tier_id != tier.tier_id ||
        proof.regime != regime.regime ||
        proof.pow_bits != regime.pow_bits ||
        proof.replica_max_openings != replica_cm.max_openings ||
        proof.B_V != tok_dims.B_V ||
        proof.batch_size != B ||
        proof.req_dims.size() != B ||
        proof.stage_a.size() != B) {
        throw std::runtime_error("Verifier: BatchInferenceProof header metadata mismatch");
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (proof.req_dims[b].prompt_len != batch_sdims[b].prompt_len ||
            proof.req_dims[b].response_len != batch_sdims[b].response_len) {
            throw std::runtime_error("Verifier: BatchInferenceProof req_dims mismatch at request " + std::to_string(b));
        }
    }

    // 4. Recompute batch_ctx from identical header transcript
    const auto bridge_layout = build_batch_bridge_layout(B, regime);
    const auto stage_b_mask_layout = build_batch_stage_b_mask_layout(regime);
    const size_t expected_bridge_ood =
        bridge_layout.has_static_ood_anchor ? static_cast<size_t>(bridge_layout.m_rows) : 0ULL;
    if (proof.t_bridge_static_ood.size() != expected_bridge_ood) {
        throw std::runtime_error("Verifier: BatchInferenceProof t_bridge_static_ood length mismatch");
    }

    Transcript tr_hdr("AZKP_BATCH_INFER_V3");
    absorb_batch_inference_public_statement(
        tr_hdr, tier, replica_cm, expected_replica_digest, tok, requests, batch_sdims, regime);
    absorb_batch_inference_roots(
        tr_hdr, bridge_layout, proof.t_bridge_root, proof.t_bridge_static_ood,
        stage_b_mask_layout, proof.stage_b_mask_root);
    tr_hdr.absorb_u64("batch_ctx", 1ULL);
    const Digest256 batch_ctx = tr_hdr.state();

    // 5. Verify Stage A for every request b = 0 .. B - 1
    const MasterTreeCommitment bridge_comm{bridge_layout, proof.t_bridge_root, proof.t_bridge_static_ood};
    std::vector<std::vector<TableEvalClaimTerm>> all_static_terms(B);
    std::vector<Digest256> end_digs(B);
    for (uint32_t b = 0; b < B; ++b) {
        const auto& req = requests[b];
        Transcript tr_b("AZKP_BATCH_STAGE_A_V3");
        tr_b.absorb_digest("bat_a/batch_ctx", batch_ctx);
        tr_b.absorb_u64("bat_a/req_idx", static_cast<uint64_t>(b));

        auto stg_out = detail::verify_online_pools_batch_stage_a(
            replica_cm, auth_tok, bridge_comm, b, req.prompt, req.response,
            proof.stage_a[b], regime, tr_b, req.max_new_tokens);
        all_static_terms[b] = std::move(stg_out.static_terms);
        end_digs[b] = stg_out.end_digest;
    }

    // 6. Verify Stage B single shared PCS opening over (Tree 0, T_bridge, T_stage_b_mask)
    Transcript tr_stage_b("AZKP_BATCH_STAGE_B_V3");
    tr_stage_b.absorb_digest("bat_b/batch_ctx", batch_ctx);
    for (uint32_t b = 0; b < B; ++b) {
        tr_stage_b.absorb_ext("bat_b/shown_" + std::to_string(b), proof.stage_a[b].shown_0);
        tr_stage_b.absorb_digest("bat_b/end_" + std::to_string(b), end_digs[b]);
    }

    VerifierPcsSession stage_b_pcs(regime);
    ARCHZKP_CHECK(stage_b_pcs.register_tree(replica_cm.to_master_tree_commitment(regime), &tr_stage_b) == 0U);
    ARCHZKP_CHECK(stage_b_pcs.register_tree(bridge_comm, &tr_stage_b) == 1U);
    const MasterTreeCommitment sb_mask_comm{stage_b_mask_layout, proof.stage_b_mask_root};
    ARCHZKP_CHECK(stage_b_pcs.register_tree(sb_mask_comm, &tr_stage_b) == 2U);

    const uint32_t log2_k_bridge = bridge_layout.tables[0].log2_elems;
    for (uint32_t b = 0; b < B; ++b) {
        LinearForm bridge_lf_b;
        bridge_lf_b.add_const(-proof.stage_a[b].shown_0);
        bridge_lf_b.add_table_eval(1U /*T_bridge*/, 0U, corner_point_protocol(b, log2_k_bridge), ExtField::one());
        for (const auto& tm : all_static_terms[b]) {
            bridge_lf_b.add_table_eval(0U /*Tree 0*/, tm.table_id, tm.point, tm.coeff);
        }
        stage_b_pcs.add_claim(std::move(bridge_lf_b));
    }

    stage_b_pcs.finalize_and_verify(proof.stage_b_pcs_proof, tr_stage_b);
}

Digest256 verify_inference_batch_with_link(const Digest256& verified_master_digest,
                                           const PublicStaticCommitment& master_cm,
                                           const PublicStaticCommitment& replica_cm,
                                           const ReplicaLinkProof& link_proof,
                                           const TokenizerSpec& tok,
                                           std::span<const BatchRequestSpec> requests,
                                           const BatchInferenceProof& batch_proof,
                                           const RegimeParams& regime) {
    const Digest256 rep_digest = verify_replica_link(
        verified_master_digest, master_cm, replica_cm, link_proof, regime);
    verify_inference_batch(rep_digest, replica_cm, tok, requests, batch_proof, regime);
    return rep_digest;
}

Digest256 verify_full_chain_batch(const PublicStaticCommitment& master_cm,
                                  const SetupProof& setup_proof,
                                  const PublicStaticCommitment& replica_cm,
                                  const ReplicaLinkProof& link_proof,
                                  const TokenizerSpec& tok,
                                  std::span<const BatchRequestSpec> requests,
                                  const BatchInferenceProof& batch_proof,
                                  const RegimeParams& regime,
                                  const Digest256* expected_master_digest) {
    const Digest256 m_digest = verify_setup(master_cm, tok, setup_proof, regime);
    if (expected_master_digest != nullptr && !constant_time_digest_eq(m_digest, *expected_master_digest)) {
        throw std::runtime_error("Verifier: verified master_cm digest does not match expected_master_digest");
    }
    return verify_inference_batch_with_link(
        m_digest, master_cm, replica_cm, link_proof, tok, requests, batch_proof, regime);
}

}  // namespace archzkp
