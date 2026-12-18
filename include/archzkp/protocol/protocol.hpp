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
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace archzkp {

// Constant-time 32-byte digest comparison (zero early-exit timing leak).
bool constant_time_digest_eq(const Digest256& a, const Digest256& b) noexcept;

// Parse a 64-character hex string into a 32-byte Digest256 / Seed256 / client_nonce.
Digest256 hex_to_digest256(const std::string& hex);

// Unified persistent GPU workspace & pinned staging arena toggle across PCS, IOP, and Pools.
// Honors ARCHZKP_GPU_ARENA=1 by default; retains reusable device/pinned buffers across steady-state
// proofs (e.g. Batch = B) to eliminate repeated cudaMalloc/cudaFree/cudaHostAlloc stalls.
void set_prover_gpu_arena_enabled(bool enabled) noexcept;
bool is_prover_gpu_arena_enabled() noexcept;
void release_prover_gpu_arena() noexcept;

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

size_t compute_symbolic_batch_inference_bytes(const TierConfig& tier,
                                              const TokenizerDims& tok_dims,
                                              std::span<const SessionDims> batch_sdims,
                                              uint64_t replica_max_openings,
                                              const RegimeParams& regime);

// ============================================================================
// Top-Level Inference Proof Container (AZKPIN03)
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

// ============================================================================
// Direct Batch = B Aggregated Inference Proof Container & APIs (AZKPBT03)
// ============================================================================

struct BatchRequestSpec {
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> response;
    uint32_t max_new_tokens = 0;
    Digest256 client_nonce{};
};

struct BatchReqDim {
    uint32_t prompt_len = 0;
    uint32_t response_len = 0;
};

struct BatchInferenceProof {
    std::string protocol_version = PROTOCOL_VERSION;
    std::string tier_id;
    SecurityRegime regime = SecurityRegime::CA_D2;
    uint32_t pow_bits = 28;
    uint64_t replica_max_openings = 0;
    uint32_t B_V = 0;
    uint32_t batch_size = 0;
    std::vector<BatchReqDim> req_dims;        // length batch_size
    Digest256 t_bridge_root{};                // 1-row ExtField bridge tree (rate_inv = 4)
    std::vector<ExtField> t_bridge_static_ood;  // length 1 iff num_ood_samples > 0 (JOHNSON_OOD), else 0
    Digest256 stage_b_mask_root{};            // Tiny 1-element periodic-mask carrier tree for Stage B 0-bit ZK
    std::vector<BatchStageAProof> stage_a;    // length batch_size
    BatSigmaPcsProof stage_b_pcs_proof;       // Single shared PCS over (Tree 0, T_bridge, T_stage_b_mask)

    void serialize(BinaryWriter& w) const;
    std::vector<uint8_t> to_bytes() const;

    static BatchInferenceProof deserialize(BinaryReader& r,
                                           const TierConfig& expected_tier,
                                           const TokenizerDims& expected_tok_dims,
                                           std::span<const SessionDims> expected_batch_sdims,
                                           uint64_t expected_replica_max_openings,
                                           const RegimeParams& expected_regime);

    static BatchInferenceProof from_bytes(std::span<const uint8_t> bytes,
                                          const TierConfig& expected_tier,
                                          const TokenizerDims& expected_tok_dims,
                                          std::span<const SessionDims> expected_batch_sdims,
                                          uint64_t expected_replica_max_openings,
                                          const RegimeParams& expected_regime);

    void save_to_file(const std::string& path) const;
    static BatchInferenceProof load_from_file(const std::string& path,
                                              const TierConfig& expected_tier,
                                              const TokenizerDims& expected_tok_dims,
                                              std::span<const SessionDims> expected_batch_sdims,
                                              uint64_t expected_replica_max_openings,
                                              const RegimeParams& expected_regime);
};

// Optional on-the-fly sequential witness generator for O(1)-RAM Batch = B proving.
using BatchWitnessGeneratorFn = std::function<BatchWitnessBus(size_t req_idx)>;

struct ProveBatchInferenceResult {
    BatchInferenceProof proof;
    uint64_t query_index = 0;  // 0-based query quota index atomically consumed (1 single unit for whole batch!)
    size_t proof_bytes = 0;    // Exact serialized byte length (verified == symbolic manifest)
    double vm_witness_ms = 0.0;
    double stage_a_ms = 0.0;
    double stage_b_ms = 0.0;
    double prove_ms = 0.0;
};

namespace detail {

// Accurate host RAM estimate for a single minimal_online_bus=true BatchWitnessBus (bytes).
uint64_t estimate_minimal_online_bus_bytes(const TierConfig& tier,
                                           const TokenizerSpec& tok,
                                           uint32_t T) noexcept;

// Choose wave end index w_end in [w_begin + 1, batch_sdims.size()] fitting safely within available host RAM.
uint32_t choose_batch_wave_end(const TierConfig& tier,
                               const TokenizerSpec& tok,
                               std::span<const SessionDims> batch_sdims,
                               uint32_t w_begin) noexcept;

}  // namespace detail

// Prove a batch of 1 <= B <= 65536 autoregressive inference requests in a single aggregated AZKPBT03 proof
// with RAM-budgeted wave VM reuse (1 CudaVmEngine per wave, keeping GPU arena & ST_W cache resident across
// all Stage-A items in the wave) and 1 single replica vault quota unit consumed for the entire batch.
// When `precomputed_buses` is empty and `witness_gen_fn` is empty, requests are processed in RAM-budgeted
// waves of size K (optionally consuming caller-supplied disposable buses for an initial wave [0, K0)).
ProveBatchInferenceResult prove_inference_batch(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const PublicStaticCommitment& replica_cm,
    const std::string& replica_vault_dir,
    std::span<const BatchRequestSpec> requests,
    const RegimeParams& regime,
    const Seed256& online_prf_seed,
    const Seed256& session_seed,
    bool prefer_cuda = true,
    const JointMasterTree* cached_static_tree = nullptr,
    std::span<const BatchWitnessBus> precomputed_buses = {},
    BatchWitnessGeneratorFn witness_gen_fn = {},
    std::vector<BatchWitnessBus>* precomputed_initial_wave_disposable = nullptr);

// Pure-CPU verifier for a single aggregated BatchInferenceProof (AZKPBT03).
void verify_inference_batch(const Digest256& expected_replica_digest,
                            const PublicStaticCommitment& replica_cm,
                            const TokenizerSpec& tok,
                            std::span<const BatchRequestSpec> requests,
                            const BatchInferenceProof& proof,
                            const RegimeParams& regime);

// Pure-CPU verifier chaining verify_replica_link -> verify_inference_batch.
Digest256 verify_inference_batch_with_link(const Digest256& verified_master_digest,
                                           const PublicStaticCommitment& master_cm,
                                           const PublicStaticCommitment& replica_cm,
                                           const ReplicaLinkProof& link_proof,
                                           const TokenizerSpec& tok,
                                           std::span<const BatchRequestSpec> requests,
                                           const BatchInferenceProof& batch_proof,
                                           const RegimeParams& regime);

// Pure-CPU full-chain verifier: verify_setup -> verify_replica_link -> verify_inference_batch.
Digest256 verify_full_chain_batch(const PublicStaticCommitment& master_cm,
                                  const SetupProof& setup_proof,
                                  const PublicStaticCommitment& replica_cm,
                                  const ReplicaLinkProof& link_proof,
                                  const TokenizerSpec& tok,
                                  std::span<const BatchRequestSpec> requests,
                                  const BatchInferenceProof& batch_proof,
                                  const RegimeParams& regime,
                                  const Digest256* expected_master_digest = nullptr);

}  // namespace archzkp
