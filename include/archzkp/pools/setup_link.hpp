#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/iop/iop.hpp"
#include "archzkp/pcs/pcs.hpp"
#include "archzkp/vm/vm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace archzkp {

// Binary container magic headers for M4 artifacts
inline constexpr char AZKP_CM_MAGIC[8]   = {'A', 'Z', 'K', 'P', 'C', 'M', '0', '1'};
inline constexpr char AZKP_SU_MAGIC[8]   = {'A', 'Z', 'K', 'P', 'S', 'U', '0', '1'};
inline constexpr char AZKP_LINK_MAGIC[8] = {'A', 'Z', 'K', 'P', 'L', 'K', '0', '1'};

// Canonical 0..43 table indices matching build_static_table_schema(tier) 1-to-1
enum StaticTableIdx : uint32_t {
    ST_ACTIVE_DRAWER  = 0,
    ST_W              = 1,
    ST_IS_REAL_EMB    = 2,
    ST_DST_EMB        = 3,
    ST_EMB_BASE       = 4,
    ST_IS_REAL_MM     = 5,
    ST_SRC_X          = 6,
    ST_ACC_SLOT       = 7,
    ST_WID            = 8,
    ST_IS_REAL_LIN    = 9,
    ST_DST_LIN        = 10,
    ST_RES_EN         = 11,
    ST_SRC_RES        = 12,
    ST_FANIN_LIN      = 13,
    ST_BETA           = 14,
    ST_IS_REAL_NORM   = 15,
    ST_SRC_NORM       = 16,
    ST_DST_NORM       = 17,
    ST_GRP_ID         = 18,
    ST_VALID_NORM_COL = 19,
    ST_GAMMA          = 20,
    ST_B_GRP          = 21,
    ST_PIVOT_NORM     = 22,
    ST_COUNT_NORM     = 23,
    ST_EFF_DIM        = 24,
    ST_M_DIM          = 25,
    ST_EPS_SCALED     = 26,
    ST_NUM_SCALE      = 27,
    ST_IS_REAL_ROPE   = 28,
    ST_SRC_ROPE       = 29,
    ST_DST_ROPE       = 30,
    ST_ROPE_AMP       = 31,
    ST_OMEGA          = 32,
    ST_IS_REAL_SWIGLU = 33,
    ST_SRC_GATE       = 34,
    ST_SRC_UP         = 35,
    ST_DST_SWIGLU     = 36,
    ST_IS_REAL_ATTN   = 37,
    ST_SRC_Q          = 38,
    ST_SRC_K          = 39,
    ST_SRC_V          = 40,
    ST_DST_O          = 41,
    ST_Q_SCALE        = 42,
    ST_W_SWA          = 43,
};

// ============================================================================
// 1. OS CSPRNG Seed Helper & Authoritative Tokenizer Digest Authentication
// ============================================================================

// Draw a cryptographically secure 32-byte random seed from the OS CSPRNG.
Seed256 generate_csprng_seed();

// Recompute the canonical personalized BLAKE2b-256 ("ARCHZKP_TOK_V1") digest from
// TokenizerSpec's public contents (V_tok, D, B_tok, B_V, V_pad, valid_vocab, is_eos).
Digest256 compute_tokenizer_digest(const TokenizerSpec& tok);

// Validate TokenizerSpec internal invariants, tier compatibility, and recomputed digest match.
void authenticate_tokenizer_spec(const TokenizerSpec& tok, const TierConfig& tier);

// ============================================================================
// 2. Static Master Tree Layout & PublicStaticCommitment (C_{M,0} and C_{M,j})
// ============================================================================

// Deterministic public-parameter-only row count m_rows of the 44-table static master matrix for `tier`.
uint64_t static_master_m_rows(const TierConfig& tier);

// Build deterministic public-parameter-only JointMatrixLayout packing all 44 static tables
// (matching build_static_table_schema(tier) 1-to-1) with b_tail = regime.static_blinding_tail_for_openings(max_openings),
// has_static_ood_anchor = (regime.num_ood_samples > 0), and ultra-flat wide geometry keeping n_code <= 2^27 << 2^32.
JointMatrixLayout build_static_master_layout(const TierConfig& tier,
                                             uint64_t max_openings,
                                             const RegimeParams& regime);

// Commit all 44 static tables of `model` into a JointMasterTree using `prf_seed`.
JointMasterTree commit_static_master_tree(const StaticModelBundle& model,
                                          const Seed256& prf_seed,
                                          uint64_t max_openings,
                                          const RegimeParams& regime,
                                          bool prefer_cuda = true);

namespace detail {

inline constexpr size_t kStaticWeightDigestShardBytes = 2ULL << 20;

// Worktree A (src/cpu/setup_link.cpp). Assemble AZKP_STATIC_PACKED_MODEL_V1
// using BLAKE3 digests of the raw W_packed shards in byte-offset order.
// Each shard covers kStaticWeightDigestShardBytes, except the final partial shard.
Digest256 canonical_static_model_digest_from_weight_shards(
    const StaticModelBundle& model, std::span<const Digest256> weight_shards);

}  // namespace detail

struct PublicStaticCommitment {
    std::string protocol_version = PROTOCOL_VERSION;
    std::string tier_id;
    SecurityRegime regime = SecurityRegime::CA_D2;
    uint32_t pow_bits = 28;
    bool is_replica = false;             // false for sealed master C_{M,0}, true for active replica C_{M,j}
    uint64_t max_openings = 0;           // Total PCS opening budget encoded into b_tail
    Digest256 tokenizer_digest{};
    Digest256 static_master_root{};
    Digest256 linked_master_digest{};    // All-zero on C_{M,0}; equals C_{M,0}.commitment_digest() on C_{M,j}
    // Commitment-time static OOD anchor evaluations A_0[r](z_static) for z_static in F_{P^3} \ F_P:
    // exact length static_master_m_rows(tier) when regime == JOHNSON_OOD, empty (0) for CA_D2 / STRICT_D3.
    std::vector<ExtField> static_ood_evals{};

    static size_t exact_wire_bytes(const TierConfig& tier, SecurityRegime regime);

    // Validate structural consistency of all commitment metadata fields.
    void validate() const;

    // Canonical domain-separated (DOMAIN_CM_DIGEST) BLAKE3-256 digest binding ALL fields.
    Digest256 commitment_digest() const;

    // Absorb all commitment fields and commitment_digest() into a Fiat-Shamir Transcript.
    void absorb_into(Transcript& tr, std::string_view prefix = "cm") const;

    // Build Verifier MasterTreeCommitment handle for registering Tree 0 in VerifierPcsSession.
    MasterTreeCommitment to_master_tree_commitment(const RegimeParams& regime_params) const;

    void serialize(BinaryWriter& w) const;
    static PublicStaticCommitment deserialize(BinaryReader& r);

    void save_to_file(const std::string& path) const;
    static PublicStaticCommitment load_from_file(const std::string& path);
};

// Reuse a validated vault's private Merkle cache or reconstruct the static tree.
// The model's in-memory packed weights must outlive the returned tree.
// Wave 3 (Worktree A, src/cpu/setup_link.cpp) retains the packed backing in the
// returned tree and reuses the fused digest when available.
JointMasterTree load_or_commit_static_master_tree(const StaticModelBundle& model,
                                                 const PublicStaticCommitment& commitment,
                                                 const ModelVaultHeader& vault_header,
                                                 const std::string& vault_dir,
                                                 const RegimeParams& regime,
                                                 bool prefer_cuda = true);

// ============================================================================
// 3. Phase-1 Offline Master Setup (C_{M,0}, pi_setup)
// ============================================================================

inline constexpr size_t NUM_SETUP_PW_GROUPS = 13;
inline constexpr size_t NUM_SETUP_STRUCTURAL_LOGUPS = 8;

struct SetupProof {
    Digest256 aux_tree_root{};                                  // Merkle root of Setup Aux Master Tree (tree_idx=1)
    std::vector<ZeroCheckProof> pw_proofs;                      // 13 shape-batched Gruen ZeroCheck proofs
    LogUpGkrProof u16_logup_proof;                              // Batched T_u16 range/topological LogUp-GKR proof
    std::vector<LogUpGkrProof> structural_logup_proofs;         // 8 structural LogUp-GKR proofs (fanin/norm/SSA/...)
    BatSigmaPcsProof pcs_proof;                                 // Single BAT-sigma + Recursive Code-Switch PCS proof

    static size_t exact_wire_bytes(const TierConfig& tier,
                                   uint64_t max_openings,
                                   const RegimeParams& regime);

    void serialize(BinaryWriter& w) const;
    static SetupProof deserialize(BinaryReader& r,
                                  const TierConfig& tier,
                                  uint64_t max_openings,
                                  const RegimeParams& regime);

    void save_to_file(const std::string& path) const;
    static SetupProof load_from_file(const std::string& path,
                                     const TierConfig& tier,
                                     uint64_t max_openings,
                                     const RegimeParams& regime);
};

struct SetupResult {
    PublicStaticCommitment master_cm;
    SetupProof proof;
    Digest256 master_digest{};
};

// Prove Phase-1 structural well-formedness on sealed master commitment C_{M,0}:
//   - Commits C_{M,0} with max_openings = max_replica_links + 1 (1 setup opening + max_replica_links link openings)
//   - Creates ModelVault(master_vault_dir) with max_queries = max_replica_links (0 online inferences ever!)
//   - Proves W[0] == 0, boundary drawers, all 11 booleans, idle defaults, int20/int24/u32/u36/index ranges,
//     strict topological DAG ordering, RMSNorm pivot barriers & T_norm_scale binding, active-only reads,
//     and SSA unique-writer multiset equality.
SetupResult prove_setup(const StaticModelBundle& model,
                        const TokenizerSpec& tok,
                        const std::string& master_vault_dir,
                        uint64_t max_replica_links,
                        const RegimeParams& regime,
                        const Seed256& master_prf_seed,
                        const Seed256& session_seed,
                        bool prefer_cuda = true);

// Consuming overload of prove_setup. Streams packed weights through Setup
// and releases the model after the proof and optional cache export.
SetupResult prove_setup_consuming(StaticModelBundle&& model,
                                  const TokenizerSpec& tok,
                                  const std::string& master_vault_dir,
                                  uint64_t max_replica_links,
                                  const RegimeParams& regime,
                                  const Seed256& master_prf_seed,
                                  const Seed256& session_seed,
                                  bool prefer_cuda = true);

// Verify (C_{M,0}, pi_setup) against public TokenizerSpec and RegimeParams.
// Validates master_cm.is_replica == false, authenticates tok.tokenizer_digest from tok's contents,
// checks every Gruen ZeroCheck, LogUp-GKR, and BAT-sigma PCS claim under DOMAIN_SETUP_TRANSCRIPT,
// and returns master_cm.commitment_digest().
Digest256 verify_setup(const PublicStaticCommitment& master_cm,
                       const TokenizerSpec& tok,
                       const SetupProof& proof,
                       const RegimeParams& regime);

// ============================================================================
// 4. Zero-Knowledge Re-Blinded Replica Link Proof (C_{M,j}, pi_link)
// ============================================================================

struct ReplicaLinkProof {
    Digest256 link_mask_root{};   // Merkle root of tiny periodic-mask carrier tree (tree_idx=2)
    BatSigmaPcsProof pcs_proof;   // Zero-knowledge 44-table equivalence proof across [C_{M,0}, C_{M,j}, mask]

    static size_t exact_wire_bytes(const TierConfig& tier,
                                   uint64_t master_max_openings,
                                   uint64_t replica_max_openings,
                                   const RegimeParams& regime);

    void serialize(BinaryWriter& w) const;
    static ReplicaLinkProof deserialize(BinaryReader& r,
                                        const TierConfig& tier,
                                        uint64_t master_max_openings,
                                        uint64_t replica_max_openings,
                                        const RegimeParams& regime);

    void save_to_file(const std::string& path) const;
    static ReplicaLinkProof load_from_file(const std::string& path,
                                           const TierConfig& tier,
                                           uint64_t master_max_openings,
                                           uint64_t replica_max_openings,
                                           const RegimeParams& regime);
};

struct ReplicaLinkResult {
    PublicStaticCommitment replica_cm;
    ReplicaLinkProof proof;
    Digest256 replica_digest{};
    uint64_t master_link_index = 0;  // 0-based link quota index consumed from master_vault
};

// Mint a fresh high-quota re-blinded replica C_{M,j} linked to sealed master C_{M,0}:
//   - Loads ModelVault(master_vault_dir), verifies master_cm matches vault root
//   - Atomically consumes 1 link quota via master_vault.consume_query_quota() BEFORE proving
//   - Commits fresh replica C_{M,j} with is_replica = true, max_openings = replica_max_queries + 1
//   - Creates ModelVault(replica_vault_dir) with max_queries = replica_max_queries
//   - Proves in zero-knowledge under DOMAIN_LINK_TRANSCRIPT that all 44 static tables agree
//     between C_{M,0} and C_{M,j} at fresh Fiat-Shamir random MLE points.
ReplicaLinkResult prove_replica_link(const StaticModelBundle& model,
                                     const PublicStaticCommitment& master_cm,
                                     const std::string& master_vault_dir,
                                     const std::string& replica_vault_dir,
                                     uint64_t replica_max_queries,
                                     const RegimeParams& regime,
                                     const Seed256& replica_prf_seed,
                                     const Seed256& session_seed,
                                     bool prefer_cuda = true);

// Consuming overload of prove_replica_link. Streams the same packed weights
// for both trees and releases the model after the proof and cache export.
ReplicaLinkResult prove_replica_link_consuming(StaticModelBundle&& model,
                                               const PublicStaticCommitment& master_cm,
                                               const std::string& master_vault_dir,
                                               const std::string& replica_vault_dir,
                                               uint64_t replica_max_queries,
                                               const RegimeParams& regime,
                                               const Seed256& replica_prf_seed,
                                               const Seed256& session_seed,
                                               bool prefer_cuda = true);

// Verify that replica_cm is a valid re-blinded replica of the previously verified master_cm
// (matching verified_master_digest, tier_id, regime, pow_bits, tokenizer_digest, and all 44 tables),
// returning replica_cm.commitment_digest().
Digest256 verify_replica_link(const Digest256& verified_master_digest,
                              const PublicStaticCommitment& master_cm,
                              const PublicStaticCommitment& replica_cm,
                              const ReplicaLinkProof& proof,
                              const RegimeParams& regime);

}  // namespace archzkp
