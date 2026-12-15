#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/pcs/pcs.hpp"
#include "archzkp/pools/online_pools.hpp"
#include "archzkp/pools/setup_link.hpp"
#include "archzkp/vm/vm.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace archzkp {

// Constant-time 32-byte digest comparison (zero early-exit timing leak).
bool constant_time_digest_eq(const Digest256& a, const Digest256& b) noexcept;

// Parse a 64-character hex string into a 32-byte Digest256 / Seed256 / client_nonce.
Digest256 hex_to_digest256(const std::string& hex);

// ============================================================================
// Symbolic Architecture-Hiding Byte-Exact Manifest (Depends ONLY on Public Dims)
// ============================================================================

size_t compute_symbolic_cm_bytes(const TierConfig& tier,
                                 SecurityRegime regime = SecurityRegime::CA_D2);

size_t compute_symbolic_setup_bytes(const TierConfig& tier,
                                    uint64_t master_max_openings,
                                    const RegimeParams& regime);

size_t compute_symbolic_link_bytes(const TierConfig& tier,
                                   uint64_t master_max_openings,
                                   uint64_t replica_max_openings,
                                   const RegimeParams& regime);

size_t compute_symbolic_inference_bytes(const TierConfig& tier,
                                        const TokenizerDims& tok_dims,
                                        const SessionDims& sdims,
                                        uint64_t replica_max_openings,
                                        const RegimeParams& regime);

// ============================================================================
// Top-Level Inference Proof Container (AZKPIN01)
// ============================================================================

struct InferenceProof {
    std::string protocol_version = PROTOCOL_VERSION;
    std::string tier_id;
    SecurityRegime regime = SecurityRegime::CA_D2;
    uint32_t pow_bits = 28;
    uint64_t replica_max_openings = 0;
    uint32_t B_V = 0;
    uint32_t prompt_len = 0;
    uint32_t response_len = 0;

    OnlinePoolsProof pools_proof;

    void serialize(BinaryWriter& w) const;
    std::vector<uint8_t> to_bytes() const;

    static InferenceProof deserialize(BinaryReader& r,
                                      const TierConfig& expected_tier,
                                      const TokenizerDims& expected_tok_dims,
                                      const SessionDims& expected_sdims,
                                      uint64_t expected_replica_max_openings,
                                      const RegimeParams& expected_regime);

    static InferenceProof from_bytes(std::span<const uint8_t> bytes,
                                     const TierConfig& expected_tier,
                                     const TokenizerDims& expected_tok_dims,
                                     const SessionDims& expected_sdims,
                                     uint64_t expected_replica_max_openings,
                                     const RegimeParams& expected_regime);

    void save_to_file(const std::string& path) const;
    static InferenceProof load_from_file(const std::string& path,
                                         const TierConfig& expected_tier,
                                         const TokenizerDims& expected_tok_dims,
                                         const SessionDims& expected_sdims,
                                         uint64_t expected_replica_max_openings,
                                         const RegimeParams& expected_regime);
};

// ============================================================================
// End-to-End Online Prover & Standalone CPU Verifier API
// ============================================================================

struct ProveInferenceResult {
    InferenceProof proof;
    uint64_t query_index = 0;  // 0-based query quota index atomically consumed from replica vault
    size_t proof_bytes = 0;    // Exact serialized byte length (verified == symbolic manifest)
    double vm_witness_ms = 0.0;
    double prove_ms = 0.0;
};

// Prove a single autoregressive inference session (prompt -> response) against a re-blinded replica C_{M,j}:
//   - Strictly rejects non-replica commitments (!replica_cm.is_replica)
//   - Authenticates tokenizer digest, online I/O + EOS rules, and vault root integrity
//   - Atomically calls ModelVault(replica_vault_dir).consume_query_quota() BEFORE proving
//   - Uses optional cached `static_tree_opt` (or commits replica static tree from vault prf_seed)
//   - Absorbs full public statement + 32-byte client_nonce under DOMAIN_INFER_TRANSCRIPT
//   - Asserts exact wire byte size == compute_symbolic_inference_bytes(...)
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
                                     bool prefer_cuda = true,
                                     const JointMasterTree* cached_static_tree = nullptr,
                                     const BatchWitnessBus* precomputed_bus = nullptr,
                                     BatchWitnessBus* disposable_bus_opt = nullptr);

// Pure-CPU verifier for a single online inference proof against a known verified replica digest.
// Strictly rejects !replica_cm.is_replica, enforces constant-time digest equality, recomputes
// tok.tokenizer_digest, validates prompt/response/EOS/max_new_tokens, and verifies all 4 pools + PCS.
void verify_inference(const Digest256& expected_replica_digest,
                      const PublicStaticCommitment& replica_cm,
                      const TokenizerSpec& tok,
                      const std::vector<uint32_t>& prompt,
                      const std::vector<uint32_t>& response,
                      uint32_t max_new_tokens,
                      const Digest256& client_nonce,
                      const InferenceProof& proof,
                      const RegimeParams& regime);

// Pure-CPU verifier chaining verify_replica_link(verified_master_digest, master_cm, replica_cm, pi_link)
// directly into verify_inference(replica_digest, replica_cm, ..., pi_infer).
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
                                     const RegimeParams& regime);

// Pure-CPU full-chain verifier: verify_setup -> verify_replica_link -> verify_inference.
// If expected_master_digest != nullptr, checks constant-time equality with verified master digest.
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
                            const Digest256* expected_master_digest = nullptr);

}  // namespace archzkp
