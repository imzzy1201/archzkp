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
    return 8ULL                                  // AZKPIN01 magic
           + 4ULL + std::strlen(PROTOCOL_VERSION) // protocol_version
           + 4ULL + tier.tier_id.size()          // tier_id
           + 1ULL                                // regime
           + 4ULL                                // pow_bits
           + 8ULL                                // replica_max_openings
           + 4ULL                                // B_V
           + 4ULL                                // prompt_len
           + 4ULL;                               // response_len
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

    const auto& pcs = pp.pcs_proof;
    total += 24ULL + pcs.m_blind.size() * 24ULL + 8ULL;
    for (const auto& tp : pcs.tree_proofs) total += measure_tree_opening_wire_bytes(tp);
    return total;
}

}  // namespace

bool detail::cuda_vm_fits_free_vram(const StaticModelBundle& model, uint32_t max_seq_len) noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    constexpr uint64_t kScratchBytes = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t eff_len = std::max<uint64_t>(2ULL, std::min<uint64_t>(max_seq_len, model.tier.T_max));
    const uint64_t w_bytes = static_cast<uint64_t>(model.w_packed_bytes());
    const uint64_t s_rows = static_cast<uint64_t>(model.tier.S_cap) + 1ULL;
    const uint64_t row_bytes = eff_len * static_cast<uint64_t>(model.tier.D) * 4ULL;
    if (row_bytes > 0ULL && s_rows > (std::numeric_limits<uint64_t>::max() / row_bytes)) {
        return false;
    }
    const uint64_t x_bytes = s_rows * row_bytes;
    if (w_bytes > std::numeric_limits<uint64_t>::max() - x_bytes) {
        return false;
    }
    const uint64_t base_bytes = w_bytes + x_bytes;
    if (base_bytes > std::numeric_limits<uint64_t>::max() - kScratchBytes) {
        return false;
    }
    const uint64_t req_vram = base_bytes + kScratchBytes;
    if (cuda::cuda_query_free_vram_bytes() >= req_vram) return true;
    cuda::cuda_iop_release_device_scratch();
    cuda::cuda_pools_release_device_scratch();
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
        if (prefer_cuda && cuda_vm_available() && detail::cuda_vm_fits_free_vram(model, sdims.T)) {
            try {
                CudaVmEngine engine(model, tok, sdims.T);
                const auto kmode = (model.tier.D == 128U)
                                       ? CudaLinearKernelMode::PTX_IMMA_3X3
                                       : CudaLinearKernelMode::DENSE_SCALAR;
                owned_bus = engine.run_batch_witness(prompt, response, max_new_tokens, kmode,
                                                     /*materialize_aux_tables=*/true,
                                                     /*minimal_online_bus=*/true);
                ran_cuda = true;
            } catch (const std::exception& ex) {
                if (std::strstr(ex.what(), "cuda") == nullptr && std::strstr(ex.what(), "CUDA") == nullptr) {
                    throw;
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

}  // namespace archzkp
