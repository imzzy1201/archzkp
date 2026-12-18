#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/iop/iop.hpp"
#include "archzkp/pcs/pcs.hpp"
#include "archzkp/pools/setup_link.hpp"
#include "archzkp/vm/vm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace archzkp {

// Binary container magic headers for serialized InferenceProof (AZKPIN03) and BatchInferenceProof (AZKPBT03)
inline constexpr char AZKP_INFER_MAGIC[8] = {'A', 'Z', 'K', 'P', 'I', 'N', '0', '3'};
inline constexpr char AZKP_BATCH_INFER_MAGIC[8] = {'A', 'Z', 'K', 'P', 'B', 'T', '0', '3'};
inline constexpr uint32_t MAX_BATCH_INFER_SIZE = 65536U;
inline constexpr uint32_t MAX_BATCH_INFER_SIZE_JOHNSON = 256U;

inline constexpr uint32_t max_batch_infer_size_for_regime(const RegimeParams& regime) noexcept {
    return (regime.regime == SecurityRegime::JOHNSON_OOD && regime.target_security_bits >= 128U)
               ? MAX_BATCH_INFER_SIZE_JOHNSON
               : MAX_BATCH_INFER_SIZE;
}

// Fixed count of Gruen ZeroChecks & LogUp-GKRs in the online 4-pool protocol (V2: LU[0..8] + unified LU[9] T_u16; lu_fn via LogUp*)
inline constexpr size_t NUM_ONLINE_ZEROCHECKS = 24;
inline constexpr size_t NUM_ONLINE_LOGUPS = 10;

// Target packed range/LUT GKR chunk bin size (2^30 -> cuts 8B GKR peak temp RAM in half to ~72 GiB; larger slices use dedicated multi-axis chunks <= 2^46)
inline constexpr uint64_t MAX_FLAT_GKR_CHUNK_ELEMS = 1ULL << 30;

// ============================================================================
// Deterministic Sorted Power-of-2 Flat Slice Bin-Packer
// ============================================================================

struct FlatSliceSpec {
    uint32_t slice_id = 0;
    uint64_t num_elems = 0;  // Must be a non-zero power of 2
};

struct FlatSlicePlacement {
    uint32_t slice_id = 0;
    uint32_t chunk_idx = 0;
    uint64_t offset = 0;      // Guaranteed exact multiple of num_elems
    uint64_t num_elems = 0;
    uint32_t log2_elems = 0;
    uint32_t log2_chunk = 0;
    uint64_t prefix_bits = 0; // offset >> log2_elems (high bits appended to slice point)

    // Extend an LSB-first slice point (len = log2_elems) into the full chunk point (len = log2_chunk).
    std::vector<ExtField> extend_point(std::span<const ExtField> sub_pt) const;
};

struct FlatPackPlan {
    std::vector<uint64_t> chunk_used;       // Active packed element count per chunk
    std::vector<uint64_t> chunk_lens;       // Power-of-2 padded length per chunk (<= MAX_FLAT_GKR_CHUNK_ELEMS)
    std::vector<FlatSlicePlacement> slices; // Indexed by slice_id (0 .. num_slices - 1)

    static FlatPackPlan build(std::span<const FlatSliceSpec> specs,
                              uint64_t max_chunk_elems = MAX_FLAT_GKR_CHUNK_ELEMS);

    // Append a non-power-of-2 public jagged tail slice onto the least-loaded chunk fitting within
    // `max_chunk_elems` (or a new chunk if none fits), updating `chunk_lens` & `log2_chunk` cleanly.
    void append_jagged_tail(uint64_t exact_elems,
                            uint32_t& chunk_idx_out,
                            uint64_t& offset_out,
                            uint64_t max_chunk_elems = MAX_FLAT_GKR_CHUNK_ELEMS);

    const FlatSlicePlacement& slice(uint32_t slice_id) const { return slices.at(slice_id); }
    size_t num_chunks() const noexcept { return chunk_lens.size(); }
};

// ============================================================================
// Canonical Online Tree Table Enums & Packed Range/LUT Slice IDs
// ============================================================================

// Fixed direct (non-chunk) tables at the front of Tree 1 (Fp, periodic-mask-bearing)
enum OnlineTree1DirectIdx : uint32_t {
    // Step 1: Global Bus, EmbedPool & Output-Only K_pad Greedy
    T1_X = 0,
    T1_WID_EMB = 1,
    T1_Y_EMB = 2,
    T1_Z_LOGIT_K = 3,
    T1_Z_STAR_K = 4,

    // Step 2: LinearPool
    T1_ACC_LIN = 5,
    T1_RES_LIN = 6,
    T1_LIN_Q_S = 7,
    T1_LIN_Y_S = 8,

    // Step 3A: RMSNorm
    T1_U_NORM = 9,
    T1_U_EFF = 10,
    T1_SIGMA_PART = 11,
    T1_R_SLOT = 12,
    T1_SIGMA_GRP = 13,
    T1_B_ODD = 14,
    T1_NORM_R_INV = 15,
    T1_NORM_NM_S = 16,
    T1_NORM_YN_S = 17,

    // Step 3B: RoPE (LSB-Parity Optimization #11: zero u_even/u_odd/y_even/y_odd tables!)
    T1_U_ROPE = 18,
    T1_ROPE_CR_HI = 19,
    T1_ROPE_SR_HI = 20,
    T1_ROPE_YE_S = 21,
    T1_ROPE_YO_S = 22,

    // Step 3C: SwiGLU
    T1_U_GATE = 23,
    T1_V_UP = 24,
    T1_SWI_X_HI = 25,
    T1_SWI_S_NEG = 26,
    T1_SWI_S_POS = 27,
    T1_SWI_Y_S = 28,

    // Step 4: Folded Lower-Triangular (T^2/2) + Diagonal (T/2) AttentionPool (Optimization #10)
    T1_Q_ATTN = 29,
    T1_K_ATTN = 30,
    T1_V_ATTN = 31,
    T1_ACC_ATTN = 32,
    T1_ATTN_QH_S = 33,
    T1_ATTN_MWIN = 34,
    T1_ATTN_SQK = 35,
    T1_ATTN_UDIFF = 36,
    T1_ATTN_BBIG = 37,
    T1_ATTN_E_TRI = 38,
    T1_ATTN_SQK_DIAG = 39,
    T1_ATTN_BBIG_DIAG = 40,
    T1_ATTN_E_DIAG = 41,
    T1_ATTN_MMAX = 42,
    T1_ATTN_JPEAK = 43,
    T1_ATTN_Z = 44,
    T1_ATTN_BPK_TRI = 45,
    T1_ATTN_APK = 46,
    T1_ATTN_BPK = 47,

    // Pre-challenge LogUp-GKR Multiplicity Columns (unified T_u16 only; jagged dg_l0/dg_l1 appended to u16/u8 chunks)
    T1_M_EMB = 48,
    T1_M_LIN_SRC_X = 49,
    T1_M_LIN_WID = 50,
    T1_M_LIN_SLOT = 51,
    T1_M_NORM_GRP = 52,
    T1_M_ATTN_PEAK = 53,
    T1_M_BUS_READS = 54,
    T1_M_U16 = 55,

    T1_NUM_DIRECT_TABLES = 56,
};

// Packed T_u16 slices inside Tree 1 U16_CHUNK[*] (jagged K_pad * V_tok dg_l0 appended to u16_plan)
enum U16SliceId : uint32_t {
    // Step 2: LinearPool Q_lin (SatRoundShift12) & Y_lin (ClampInt24)
    U16_LIN_Q_YLO = 0,
    U16_LIN_Q_D0 = 1,
    U16_LIN_Q_D1 = 2,
    U16_LIN_Q_D2 = 3,
    U16_LIN_Y_LO = 4,
    U16_LIN_Y_D0 = 5,
    U16_LIN_Y_D1 = 6,

    // Step 3A: RMSNorm 3D (N_mid, Y_norm) & 2D (isqrt, h_half, r_inv, rem_inv)
    U16_NORM_NM_YLO = 7,
    U16_NORM_NM_D0 = 8,
    U16_NORM_NM_D1 = 9,
    U16_NORM_NM_D2 = 10,
    U16_NORM_YN_YLO = 11,
    U16_NORM_YN_D0 = 12,
    U16_NORM_YN_D1 = 13,
    U16_NORM_SG_L0 = 14,
    U16_NORM_SG_L1 = 15,
    U16_NORM_SGM1_L0 = 16,
    U16_NORM_SGM1_L1 = 17,
    U16_NORM_RS_L0 = 18,
    U16_NORM_RS_L1 = 19,
    U16_NORM_GS_L0 = 20,
    U16_NORM_GS_L1 = 21,
    U16_NORM_HH_L0 = 22,
    U16_NORM_HH_L1 = 23,
    U16_NORM_RI_L0 = 24,
    U16_NORM_RI_L1 = 25,
    U16_NORM_RM_L0 = 26,
    U16_NORM_RM_L1 = 27,
    U16_NORM_GI_L0 = 28,
    U16_NORM_GI_L1 = 29,

    // Step 3B: RoPE
    U16_ROPE_Y_LO = 30,
    U16_ROPE_QROT_LO = 31,
    U16_ROPE_PHI = 32,
    U16_ROPE_LOROT = 33,
    U16_ROPE_CR_LO = 34,
    U16_ROPE_SR_LO = 35,
    U16_ROPE_YE_D0 = 36,
    U16_ROPE_YE_D1 = 37,
    U16_ROPE_YO_D0 = 38,
    U16_ROPE_YO_D1 = 39,

    // Step 3C: SwiGLU
    U16_SWI_X_LO = 40,
    U16_SWI_SD0 = 41,
    U16_SWI_SD1 = 42,
    U16_SWI_YLO = 43,
    U16_SWI_D0 = 44,
    U16_SWI_D1 = 45,

    // Step 4: AttentionPool (3D, Tri, Diag, Row)
    U16_ATTN_QH_YLO = 46,
    U16_ATTN_QH_D0 = 47,
    U16_ATTN_QH_D1 = 48,
    U16_ATTN_OA_YLO = 49,
    U16_ATTN_RA_L0 = 50,
    U16_ATTN_RA_L1 = 51,
    U16_ATTN_RG_L0 = 52,
    U16_ATTN_RG_L1 = 53,
    U16_ATTN_DIN_L0 = 54,
    U16_ATTN_DOUT_L0 = 55,
    U16_ATTN_SQK_L0 = 56,
    U16_ATTN_SQK_L1 = 57,
    U16_ATTN_SQK_L2 = 58,
    U16_ATTN_UIDX = 59,
    U16_ATTN_DBIG_L0 = 60,
    U16_ATTN_DBIG_L1 = 61,
    U16_ATTN_DBIG_L2 = 62,
    U16_ATTN_SQKD_L0 = 63,
    U16_ATTN_SQKD_L1 = 64,
    U16_ATTN_SQKD_L2 = 65,
    U16_ATTN_UIDX_D = 66,
    U16_ATTN_DBIGD_L0 = 67,
    U16_ATTN_DBIGD_L1 = 68,
    U16_ATTN_DBIGD_L2 = 69,
    U16_ATTN_DPK_L0 = 70,

    NUM_U16_SLICES = 71,
};

// Packed T_u12 slices inside Tree 1 U12_CHUNK[*] (folded into unified T_u16 via (x, 16*x))
enum U12SliceId : uint32_t {
    U12_LIN_Q_R = 0,
    U12_NORM_NM_R = 1,
    U12_NORM_YN_R = 2,
    U12_ROPE_R_CROT = 3,
    U12_ROPE_R_SROT = 4,
    U12_ROPE_R_YE = 5,
    U12_ROPE_R_YO = 6,
    U12_SWI_R = 7,
    U12_ATTN_QH_R = 8,
    U12_ATTN_R_QK = 9,
    U12_ATTN_R_QK_DIAG = 10,

    NUM_U12_SLICES = 11,
};

// Packed T_u8 slices inside Tree 1 U8_CHUNK[*] (dg_l1 lives in direct jagged T1_GREEDY_DG_L1; folded into T_u16 via (x, 256*x))
enum U8SliceId : uint32_t {
    U8_LIN_Q_YHI = 0,
    U8_LIN_Y_HI = 1,
    U8_NORM_NM_YHI = 2,
    U8_NORM_YN_YHI = 3,
    U8_ROPE_Y_HI = 4,
    U8_ROPE_QROT_HI = 5,
    U8_SWI_YHI = 6,
    U8_SWI_D2 = 7,
    U8_ATTN_QH_YHI = 8,
    U8_ATTN_OA_YHI = 9,
    U8_ATTN_RA_L2 = 10,
    U8_ATTN_RG_L2 = 11,
    U8_ATTN_DIN_L1 = 12,
    U8_ATTN_DOUT_L1 = 13,
    U8_ATTN_DPK_L1 = 14,

    NUM_U8_SLICES = 15,
};

// Logical T_fn indexed evaluation queries proved via LogUp* pushforward (ZERO committed fn_idx/fn_val columns!)
enum FnSliceId : uint32_t {
    FN_SWI_SILU = 0,
    FN_ROPE_COS = 1,
    FN_ROPE_SIN = 2,
    FN_ATTN_EXP_TRI = 3,
    FN_ATTN_EXP_DIAG = 4,

    NUM_FN_SLICES = 5,
};

// Tree 2: Round-1 Challenge-Dependent ExtField Master Tree (30 tables incl. LogUp* T2_M_FN_PUSH)
enum OnlineTree2Idx : uint32_t {
    T2_W_STAR_EMB = 0,
    T2_Y_STAR_EMB = 1,
    T2_Z_LOGIT_K_FOLD = 2,
    T2_X_LOGIT_T_FOLD = 3,
    T2_A_ACC = 4,
    T2_U_BAR = 5,
    T2_W_BAR = 6,
    T2_P_MM = 7,
    T2_G_SLOT = 8,
    T2_SP_BAR = 9,
    T2_SIG_BAR = 10,
    T2_G_GRP = 11,
    T2_A_STAR_ATTN = 12,
    T2_V_STAR_ATTN = 13,
    T2_D_BUS = 14,

    // 8 Read-port 1D bus fingerprints
    T2_RD_RES_LIN = 15,
    T2_RD_U_NORM = 16,
    T2_RD_U_ROPE = 17,
    T2_RD_U_GATE = 18,
    T2_RD_V_UP = 19,
    T2_RD_Q_ATTN = 20,
    T2_RD_K_ATTN = 21,
    T2_RD_V_ATTN = 22,

    // 6 Write-port 1D bus fingerprints
    T2_WR_Y_EMB = 23,
    T2_WR_Y_LIN = 24,
    T2_WR_Y_NORM = 25,
    T2_WR_Y_ROPE = 26,
    T2_WR_Y_SWIGLU = 27,
    T2_WR_O_ATTN = 28,

    // LogUp* pushforward multiplicity column over T_fn (2^19 ExtField elements)
    T2_M_FN_PUSH = 29,

    NUM_TREE2_TABLES = 30,
};

// Tree 3: Round-2 Tiny 1D LinearPool Single-Pass 2-Axis AuthFold Tree (4 tables, NO W_bar / X_bar!)
enum OnlineTree3Idx : uint32_t {
    T3_U_TILDE = 0,
    T3_W_TILDE = 1,
    T3_X_TILDE = 2,
    T3_WB_TILDE = 3,

    NUM_TREE3_TABLES = 4,
};

// ============================================================================
// Public-Parameter-Only Online Layout & Symbolic Shape Planner
// ============================================================================

struct OnlineZcShapeMeta {
    ZeroCheckMode mode = ZeroCheckMode::POINTWISE;
    uint32_t num_vars = 0;
    uint32_t degree = 2;
    uint32_t priv_degree = 2;
    uint32_t num_end_values = 0;
};

struct OnlineLogUpShapeMeta {
    std::vector<uint32_t> query_log2_sizes;
    uint32_t table_log2_size = 0;
};

struct OnlinePoolPlan {
    FlatPackPlan u16_plan;
    FlatPackPlan u12_plan;
    FlatPackPlan u8_plan;

    // Starting Tree 1 logical table IDs for each packed chunk group
    uint32_t t1_u16_base = 0;
    uint32_t t1_u12_base = 0;
    uint32_t t1_u8_base = 0;
    uint32_t t1_total_tables = 0;

    // Jagged K_pad * V_tok greedy difference limb placements appended inside u16_plan / u8_plan
    uint32_t dg_l0_chunk = 0;
    uint64_t dg_l0_offset = 0;
    uint32_t dg_l1_chunk = 0;
    uint64_t dg_l1_offset = 0;

    // Public-shape Jagged PCS packing plan for Tree 1 (II.3)
    JaggedPackPlan jagged_t1;

    std::array<OnlineZcShapeMeta, NUM_ONLINE_ZEROCHECKS> zc_metas;
    std::array<OnlineLogUpShapeMeta, NUM_ONLINE_LOGUPS> logup_metas;
    OnlineLogUpShapeMeta lu_fn_meta;  // 4-tree LogUp* pushforward over T_fn (2^19, RoPE cos+sin MSB-paired)

    uint64_t required_mask_slots = 0;

    JointMatrixLayout tree0_layout;
    JointMatrixLayout tree1_layout;
    JointMatrixLayout tree2_layout;
    JointMatrixLayout tree3_layout;

    static OnlinePoolPlan build(const TierConfig& tier,
                                const TokenizerDims& tok_dims,
                                const SessionDims& sdims,
                                uint64_t replica_max_openings,
                                const RegimeParams& regime);
};

// ============================================================================
// Online 4-Pool Proof Container & Exact Symbolic Wire-Byte Computation
// ============================================================================

struct OnlinePoolsProof {
    Digest256 tree1_root{};
    Digest256 tree2_root{};
    Digest256 tree3_root{};

    ExtField s_logit_bridge_shown = ExtField::zero();
    ExtField s_attn_diag_shown = ExtField::zero();

    std::vector<ZeroCheckProof> zc_proofs;    // Exactly NUM_ONLINE_ZEROCHECKS
    std::vector<LogUpGkrProof> logup_proofs;  // Exactly NUM_ONLINE_LOGUPS (LU[0..8] + unified LU[9] T_u16)
    LogUpStarProof lu_fn_proof;               // II.4 LogUp* pushforward evaluation proof for T_fn (2^19)
    JaggedReductionProof tree1_jagged_proof;  // II.3 Public-shape Jagged PCS reduction proof for Tree 1
    BatSigmaPcsProof pcs_proof;               // Unified 4-tree BAT-sigma + Code-Switch PCS proof

    static size_t exact_wire_bytes(const TierConfig& tier,
                                   const TokenizerDims& tok_dims,
                                   const SessionDims& sdims,
                                   uint64_t replica_max_openings,
                                   const RegimeParams& regime);

    void serialize(BinaryWriter& w) const;
    static OnlinePoolsProof deserialize(BinaryReader& r,
                                        const TierConfig& tier,
                                        const TokenizerDims& tok_dims,
                                        const SessionDims& sdims,
                                        uint64_t replica_max_openings,
                                        const RegimeParams& regime);
};

// ============================================================================
// Direct Batch = B Aggregated Proving Layouts & Per-Request Stage-A Proof (AZKPBT03)
// ============================================================================

// Deterministic public-parameter-only layout of the 1-row ExtField bridge tree T_bridge
// (tree_id=4, online_rs_rate_inv=4, has_static_ood_anchor=(regime.num_ood_samples > 0),
// b_tail=(B+1)*per_opening_blinding_slots_for(true) + (has_static_ood_anchor ? 3*num_ood_samples : 0)).
JointMatrixLayout build_batch_bridge_layout(uint32_t batch_size, const RegimeParams& regime);

// Deterministic public-parameter-only layout of the tiny 1-element periodic-mask carrier tree
// used in Stage B (tree_id=5, online_rs_rate_inv=4, attach_periodic_mask=true) for 0-bit ZK
// of Tree 0's Row-Merge SumCheck and partial tree sum.
JointMatrixLayout build_batch_stage_b_mask_layout(const RegimeParams& regime);

struct BatchStageAProof {
    Digest256 tree1_root{};
    Digest256 tree2_root{};
    Digest256 tree3_root{};

    ExtField s_logit_bridge_shown = ExtField::zero();
    ExtField s_attn_diag_shown = ExtField::zero();

    std::vector<ZeroCheckProof> zc_proofs;    // Exactly NUM_ONLINE_ZEROCHECKS (24)
    std::vector<LogUpGkrProof> logup_proofs;  // Exactly NUM_ONLINE_LOGUPS (10)
    LogUpStarProof lu_fn_proof;               // LogUp* pushforward evaluation proof for T_fn (2^19)
    JaggedReductionProof tree1_jagged_proof;  // Public-shape Jagged PCS reduction proof for Tree 1^(b)
    ExtField shown_0 = ExtField::zero();      // Bridge-masked static scalar S_0^(b) + M_bridge[b]
    BatSigmaPcsProof online_pcs_proof;        // 4-tree PCS over (Tree 1^(b), Tree 2^(b), Tree 3^(b), T_bridge)

    static size_t exact_wire_bytes(const TierConfig& tier,
                                   const TokenizerDims& tok_dims,
                                   const SessionDims& sdims,
                                   uint64_t replica_max_openings,
                                   const JointMatrixLayout& bridge_layout,
                                   const RegimeParams& regime);

    void serialize(BinaryWriter& w) const;
    static BatchStageAProof deserialize(BinaryReader& r,
                                        const TierConfig& tier,
                                        const TokenizerDims& tok_dims,
                                        const SessionDims& sdims,
                                        uint64_t replica_max_openings,
                                        const JointMatrixLayout& bridge_layout,
                                        const RegimeParams& regime);
};

// ============================================================================
// Prover & Standalone CPU Verifier Entrypoints
// ============================================================================

OnlinePoolsProof prove_online_pools(const StaticModelBundle& model,
                                    const TokenizerSpec& tok,
                                    const JointMasterTree& static_tree,
                                    const PublicStaticCommitment& replica_cm,
                                    const BatchWitnessBus& bus,
                                    const std::vector<uint32_t>& prompt,
                                    const std::vector<uint32_t>& response,
                                    const RegimeParams& regime,
                                    const Seed256& online_prf_seed,
                                    const Seed256& session_seed,
                                    Transcript& tr,
                                    bool prefer_cuda = true,
                                    BatchWitnessBus* disposable_bus_opt = nullptr);

void verify_online_pools(const PublicStaticCommitment& replica_cm,
                         const TokenizerSpec& tok,
                         const std::vector<uint32_t>& prompt,
                         const std::vector<uint32_t>& response,
                         const OnlinePoolsProof& proof,
                         const RegimeParams& regime,
                         Transcript& tr,
                         std::optional<uint32_t> max_new_tokens_opt = std::nullopt);

namespace detail {

// Unforgeable capability token certifying `tok` passed `authenticate_tokenizer_spec(tok, tier)`
// (tier dimension validation + full BLAKE2b-256 tokenizer_digest verification + vocab/EOS bounds).
// Constructible ONLY via `authenticate_tokenizer_for_tier(tok, tier)`.
class AuthenticatedTokenizerRef {
public:
    const TokenizerSpec& tok() const noexcept { return *tok_; }
    const std::string& tier_id() const noexcept { return tier_id_; }

private:
    const TokenizerSpec* tok_;
    std::string tier_id_;

    AuthenticatedTokenizerRef(const TokenizerSpec& tok, std::string tier_id)
        : tok_(&tok), tier_id_(std::move(tier_id)) {}

    friend AuthenticatedTokenizerRef authenticate_tokenizer_for_tier(const TokenizerSpec& tok,
                                                                     const TierConfig& tier);
};

AuthenticatedTokenizerRef authenticate_tokenizer_for_tier(const TokenizerSpec& tok,
                                                          const TierConfig& tier);
AuthenticatedTokenizerRef authenticate_tokenizer_for_tier(TokenizerSpec&& tok,
                                                          const TierConfig& tier) = delete;
AuthenticatedTokenizerRef authenticate_tokenizer_for_tier(const TokenizerSpec&& tok,
                                                          const TierConfig& tier) = delete;

void validate_authenticated_online_io(const AuthenticatedTokenizerRef& auth_tok,
                                      const std::vector<uint32_t>& prompt,
                                      const std::vector<uint32_t>& response,
                                      uint32_t max_new_tokens,
                                      const TierConfig& tier);

bool cuda_vm_fits_free_vram(const StaticModelBundle& model, uint32_t max_seq_len) noexcept;

OnlinePoolsProof prove_online_pools_authenticated(const StaticModelBundle& model,
                                                  const AuthenticatedTokenizerRef& auth_tok,
                                                  const JointMasterTree& static_tree,
                                                  const PublicStaticCommitment& replica_cm,
                                                  const BatchWitnessBus& bus,
                                                  const std::vector<uint32_t>& prompt,
                                                  const std::vector<uint32_t>& response,
                                                  const RegimeParams& regime,
                                                  const Seed256& online_prf_seed,
                                                  const Seed256& session_seed,
                                                  Transcript& tr,
                                                  bool prefer_cuda = true,
                                                  BatchWitnessBus* disposable_bus_opt = nullptr);

void verify_online_pools_authenticated(const PublicStaticCommitment& replica_cm,
                                       const AuthenticatedTokenizerRef& auth_tok,
                                       const std::vector<uint32_t>& prompt,
                                       const std::vector<uint32_t>& response,
                                       const OnlinePoolsProof& proof,
                                       const RegimeParams& regime,
                                       Transcript& tr,
                                       std::optional<uint32_t> max_new_tokens_opt = std::nullopt);

struct BatchStageAProverOutput {
    BatchStageAProof proof;
    std::vector<TableEvalClaimTerm> static_terms;  // Compact Tree 0 terms scaled by beta_fold^m for Stage B
    Digest256 end_digest{};                        // tr_b.squeeze_digest("bat_a/end")
};

struct BatchStageAVerifierOutput {
    std::vector<TableEvalClaimTerm> static_terms;
    Digest256 end_digest{};
};

BatchStageAProverOutput prove_online_pools_batch_stage_a(
    const StaticModelBundle& model,
    const AuthenticatedTokenizerRef& auth_tok,
    const JointMasterTree& static_tree,
    const PublicStaticCommitment& replica_cm,
    const JointMasterTree& bridge_tree,
    ExtField m_bridge_b,
    uint32_t batch_idx,
    const BatchWitnessBus& bus,
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    const RegimeParams& regime,
    const Seed256& online_prf_seed_b,
    const Seed256& session_seed_b,
    Transcript& tr_b,
    bool prefer_cuda = true,
    BatchWitnessBus* disposable_bus_opt = nullptr);

BatchStageAVerifierOutput verify_online_pools_batch_stage_a(
    const PublicStaticCommitment& replica_cm,
    const AuthenticatedTokenizerRef& auth_tok,
    const MasterTreeCommitment& bridge_comm,
    uint32_t batch_idx,
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    const BatchStageAProof& proof,
    const RegimeParams& regime,
    Transcript& tr_b,
    std::optional<uint32_t> max_new_tokens_opt = std::nullopt);

// ============================================================================
// Cached Per-Model Active/Idle Descriptors & Multiplicity Base Counts
// ============================================================================

struct PoolsSlotRun {
    uint32_t start = 0U;
    uint32_t count = 0U;
};

struct PoolsModelDescriptors {
    uint32_t T = 0U;

    // Compact active-slot index lists
    std::vector<uint32_t> active_drawer_ids;
    std::vector<uint32_t> active_emb_ids;
    std::vector<uint32_t> active_lin_ids;
    std::vector<uint32_t> active_norm_ids;
    std::vector<uint32_t> active_grp_ids;
    std::vector<uint32_t> active_rope_ids;
    std::vector<uint32_t> active_swiglu_ids;
    std::vector<uint32_t> active_attn_ids;
    std::vector<uint32_t> active_mm_ids;

    // Contiguous active/idle runs [start, count) for zero-overhead coalesced GPU/host packing
    std::vector<PoolsSlotRun> active_drawer_runs;
    std::vector<PoolsSlotRun> active_emb_runs;
    std::vector<PoolsSlotRun> active_lin_runs;
    std::vector<PoolsSlotRun> idle_lin_runs;
    std::vector<PoolsSlotRun> active_norm_runs;
    std::vector<PoolsSlotRun> idle_norm_runs;
    std::vector<PoolsSlotRun> active_rope_runs;
    std::vector<PoolsSlotRun> idle_rope_runs;
    std::vector<PoolsSlotRun> active_swiglu_runs;
    std::vector<PoolsSlotRun> idle_swiglu_runs;
    std::vector<PoolsSlotRun> active_attn_runs;
    std::vector<PoolsSlotRun> idle_attn_runs;

    uint32_t num_idle_lin = 0U;
    uint32_t num_idle_norm = 0U;
    uint32_t num_idle_rope = 0U;
    uint32_t num_idle_swiglu = 0U;
    uint32_t num_idle_attn = 0U;

    // Precomputed static multiplicity columns (independent of bus/T)
    std::vector<uint32_t> base_m_lin_src_x;  // (S_cap,)
    std::vector<uint32_t> base_m_lin_wid;    // (R_cap,)
    std::vector<uint32_t> base_m_lin_slot;   // (N_lin,)
    std::vector<uint32_t> base_m_norm_grp;   // (G_norm,)
    std::vector<uint32_t> base_m_bus_reads;  // (S_cap,)

    // Precomputed exact idle-slot histogram base counts over [U16(65536), U12(4096), U8(256)]
    static constexpr uint32_t kHistBins = T_U16_SIZE + T_U12_SIZE + 256U;
    std::vector<uint64_t> idle_hist_base_counts;  // (kHistBins,)
    std::array<uint64_t, 3> idle_range_cells{};   // [u16_idle_cells, u12_idle_cells, u8_idle_cells]

    // Static first_op[r] = min { i : wid[i] == r } (or I_mm if unused)
    std::vector<uint32_t> first_op;  // (R_cap,)

    // Verified non-zero weight block IDs in ST_W (verified by scanning actual W bytes!)
    bool has_nonzero_w_blocks = false;
    std::vector<uint32_t> nonzero_w_block_ids;
};

// Thread-safe per-(static_root/struct_digest, tier_id, T) descriptor cache.
std::shared_ptr<const PoolsModelDescriptors> get_or_build_pools_model_descriptors(
    const StaticModelBundle& model,
    uint32_t T,
    const Digest256* static_root_opt = nullptr,
    const JointMasterTree* static_tree_opt = nullptr);

}  // namespace detail

// ============================================================================
// CUDA Streaming Acceleration Kernels (implemented in src/cuda/pools_stream.cu)
// ============================================================================

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {

// Stream-fold packed 3-byte signed int20 W_packed[R_cap, D, D] over axis 2 with eq_c[D] -> out[R_cap, D].
void cuda_auth_fold_w_packed_1axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_rd);

// Single-pass 2-axis stream-fold of W_packed[R_cap, D, D] over (k, c) with eq_k[D], eq_c[D] -> out[R_cap].
void cuda_auth_fold_w_packed_2axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_r);

// Stream-fold 3D int32 tensor X[A, B, C] over axes {1, 2} with eq_b[B], eq_c[C] -> out[A].
void cuda_auth_fold_i32_bc(std::span<const int32_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a,
                           std::span<const uint32_t> active_ids = {});

// Stream-fold 3D int64 tensor Acc[A, B, C] over axes {1, 2} with eq_b[B], eq_c[C] -> out[A].
void cuda_auth_fold_i64_bc(std::span<const int64_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a);

// Stream-fold 3D int32 tensor X[A, B, C] over axis 1 with eq_b[B] -> out[A, C].
void cuda_auth_fold_i32_b(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_ac);

// Stream-fold 3D int32 tensor X[A, B, C] over axis 2 with eq_c[C] -> out[A, B].
void cuda_auth_fold_i32_c(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_ab);

// Stream-fold 2D ExtField tensor M[A, B] over axis 1 with eq_b[B] -> out[A].
void cuda_auth_fold_ext_b(std::span<const ExtField> src_ab,
                          uint32_t A,
                          uint32_t B,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_a);

// Query currently available GPU VRAM bytes (returns 0 if CUDA query fails).
size_t cuda_pools_free_vram_bytes() noexcept;

// Stream-fold 3D int64 tensor Acc[A, B, C] over axis 2 with eq_c[C] -> out[A, B].
void cuda_auth_fold_i64_c(std::span<const int64_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_ab);

// GPU fused SatRoundShift12 witness limb generator (chunked, exact int64 arithmetic).
void cuda_sat_round_shift12_witness(std::span<const int64_t> acc_signed,
                                    std::span<Fp> y_lo_out,
                                    std::span<Fp> y_hi_out,
                                    std::span<Fp> r_out,
                                    std::span<Fp> s_out,
                                    std::span<Fp> d0_out,
                                    std::span<Fp> d1_out,
                                    std::span<Fp> d2_out);

// GPU fused Acc_lin -> Fp + SatRoundShift12 witness limb generator (returns false if insufficient VRAM).
bool cuda_lin_srs12_and_fp_witness(std::span<const int64_t> acc_signed,
                                   std::span<Fp> acc_fp_out,
                                   std::span<Fp> y_lo_out,
                                   std::span<Fp> y_hi_out,
                                   std::span<Fp> r_out,
                                   std::span<Fp> s_out,
                                   std::span<Fp> d0_out,
                                   std::span<Fp> d1_out,
                                   std::span<Fp> d2_out);

// GPU ClampInt24 witness limb generator (returns false if insufficient VRAM).
bool cuda_clamp_int24_witness(std::span<const int64_t> z_signed,
                              std::span<Fp> y_lo_out,
                              std::span<Fp> y_hi_out,
                              std::span<Fp> s_out,
                              std::span<Fp> d0_out,
                              std::span<Fp> d1_out);

// GPU primary integer-to-Fp streaming conversions (return false if insufficient VRAM).
bool cuda_convert_i32_to_fp(std::span<const int32_t> src, std::span<Fp> dst);
bool cuda_convert_i64_to_fp(std::span<const int64_t> src, std::span<Fp> dst);
bool cuda_convert_u32_to_fp(std::span<const uint32_t> src, std::span<Fp> dst);
bool cuda_convert_u64_to_fp(std::span<const uint64_t> src, std::span<Fp> dst);

// GPU Step 3A RMSNorm 3D (B_norm, T, D) fused witness limb generator.
struct NormSlot3OutSpans {
    std::span<Fp> nm_ylo, nm_yhi, nm_r, nm_s, nm_d0, nm_d1, nm_d2;
    std::span<Fp> yn_ylo, yn_yhi, yn_r, yn_s, yn_d0, yn_d1;
};
bool cuda_norm_slot3_witness(uint32_t B_norm,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> u_eff,
                             std::span<const uint64_t> r_slot,
                             std::span<const int32_t> n_mid,
                             std::span<const int32_t> gamma,
                             const NormSlot3OutSpans& out);

// GPU Step 3B RoPE witness limb generators.
bool cuda_rope_y_split_witness(std::span<const int32_t> y_rope,
                               std::span<Fp> yr_lo,
                               std::span<Fp> yr_hi);

struct RopeHalfOutSpans {
    std::span<Fp> qrot_lo, qrot_hi, phi, lo;
    std::span<Fp> cr_lo, cr_hi, sr_lo, sr_hi;
    std::span<Fp> r_crot, r_srot;
    std::span<Fp> ye_s, ye_d0, ye_d1, r_ye;
    std::span<Fp> yo_s, yo_d0, yo_d1, r_yo;
    std::span<Fp> cos_idx, cos_val, sin_idx, sin_val;
};
bool cuda_rope_half_witness(uint32_t B_rope,
                            uint32_t T,
                            uint32_t D,
                            std::span<const int32_t> u_rope,
                            std::span<const uint32_t> rope_amp,
                            std::span<const uint32_t> q_rot,
                            std::span<const uint32_t> phi_rot,
                            std::span<const uint32_t> lo_rot,
                            std::span<const int32_t> c_raw,
                            std::span<const int32_t> s_raw,
                            std::span<const int32_t> c_rot,
                            std::span<const int32_t> s_rot,
                            const RopeHalfOutSpans& out);

// GPU Step 3C SwiGLU fused witness limb generator.
struct SwigluOutSpans {
    std::span<Fp> u_gate_fp, v_up_fp;
    std::span<Fp> x_lo, x_hi, s_neg, s_pos, sd0, sd1;
    std::span<Fp> f_idx, f_val;
    std::span<Fp> y_lo, y_hi, r_p, y_s, d0, d1, d2;
};
bool cuda_swiglu_witness(std::span<const int32_t> u_gate,
                         std::span<const int32_t> v_up,
                         std::span<const int32_t> s_silu,
                         std::span<const int32_t> t_fn_silu,
                         const SwigluOutSpans& out);

// GPU Step 4 AttentionPool 3D (B_attn, T, D) witness limb generator.
struct AttnFeat3OutSpans {
    std::span<Fp> qh_ylo, qh_yhi, qh_r, qh_s, qh_d0, qh_d1;
    std::span<Fp> oa_ylo, oa_yhi;
    std::span<Fp> ra0, ra1, ra2, rg0, rg1, rg2;
};
bool cuda_attn_feat3_witness(uint32_t B_attn,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> q_attn,
                             std::span<const uint32_t> q_scale,
                             std::span<const int32_t> o_attn,
                             std::span<const uint64_t> rem_attn,
                             std::span<const int64_t> z_attn,
                             const AttnFeat3OutSpans& out);

// GPU Step 4 AttentionPool causal lower-triangular (B_attn, T/2, T) folding witness generator.
struct AttnTriInSpans {
    std::span<const uint32_t> m_win, d_in, d_out, b_big, u_idx, raw_exp, e_attn;
    std::span<const int64_t> s_qk, u_diff, r_qk, d_big;
};
struct AttnTriOutSpans {
    std::span<Fp> m_win, s_qk, u_diff, b_big, e_tri;
    std::span<Fp> din0, din1, dout0, dout1;
    std::span<Fp> sqk0, sqk1, sqk2, r_qk;
    std::span<Fp> u_idx, exp_idx, exp_val;
    std::span<Fp> db0, db1, db2;
};
bool cuda_attn_tri_fold_witness(uint32_t B_attn,
                                uint32_t T,
                                const AttnTriInSpans& in,
                                const AttnTriOutSpans& out);

// GPU Step 4 AttentionPool upper-half diagonal (B_attn, T/2) witness generator.
struct AttnDiagOutSpans {
    std::span<Fp> sqk_d, bbig_d, e_diag;
    std::span<Fp> sqkd0, sqkd1, sqkd2, r_qkd;
    std::span<Fp> uidx_d, expd_idx, expd_val;
    std::span<Fp> dbd0, dbd1, dbd2;
};
bool cuda_attn_diag_witness(uint32_t B_attn,
                            uint32_t T,
                            std::span<const int64_t> s_qk,
                            std::span<const uint32_t> b_big,
                            std::span<const uint32_t> e_attn,
                            std::span<const int64_t> r_qk,
                            std::span<const uint32_t> u_idx,
                            std::span<const uint32_t> raw_exp,
                            std::span<const int64_t> d_big,
                            const AttnDiagOutSpans& out);

// GPU Step 4 AttentionPool per-row peak routing + m_attn_peak multiplicity accumulator.
bool cuda_attn_peak_route_witness(uint32_t B_attn,
                                  uint32_t T,
                                  std::span<const uint32_t> j_peak,
                                  std::span<Fp> bpk_tri,
                                  std::span<Fp> apk,
                                  std::span<Fp> bpk,
                                  std::span<Fp> dpk0,
                                  std::span<Fp> dpk1,
                                  std::span<Fp> m_attn_peak);

// GPU range/LUT histogram accumulator into uint64_t counts[num_bins].
void cuda_accumulate_histogram_fp(std::span<const Fp> values,
                                  uint32_t num_bins,
                                  std::span<uint64_t> counts_in_out);

// Release reusable GPU scratch & pinned staging buffers held by pools_stream.cu.
// When persistent pools GPU arena retention is enabled (cuda_set_pools_arena_enabled(true) or
// ARCHZKP_GPU_ARENA=1), cuda_pools_release_scratch() syncs streams without freeing retained buffers.
void cuda_pools_release_scratch() noexcept;
void cuda_pools_release_device_scratch() noexcept;

// Enable/disable persistent GPU arena retention in pools_stream.cu (honors ARCHZKP_GPU_ARENA=1).
void cuda_set_pools_arena_enabled(bool enabled) noexcept;
bool cuda_is_pools_arena_enabled() noexcept;
void cuda_release_pools_arena() noexcept;

// Optional GPU-resident cache for LinearPool Round-1 folded x_bar[S_cap, D] & w_bar[R_cap, D],
// enabling sub-millisecond GPU T2_P_MM and Tree-3 T3_X_TILDE / T3_WB_TILDE without re-uploading W_packed.
struct GpuLinBarCache {
    void* impl = nullptr;
    GpuLinBarCache() = default;
    GpuLinBarCache(const GpuLinBarCache&) = delete;
    GpuLinBarCache& operator=(const GpuLinBarCache&) = delete;
    GpuLinBarCache(GpuLinBarCache&& o) noexcept : impl(o.impl) { o.impl = nullptr; }
    GpuLinBarCache& operator=(GpuLinBarCache&& o) noexcept;
    ~GpuLinBarCache();
    void release() noexcept;
    bool has_x_bar() const noexcept;
    bool has_w_bar() const noexcept;
    bool has_mm_bars() const noexcept;
};

// Single-pass double-buffered pinned H2D dual 1-axis fold of W_packed[R_cap, D, D] over axis 2:
//   out_emb_rd[r, k] = sum_c eq_emb_c[c] * W[r, k, c]
//   out_mm_rd[r, k]  = sum_c eq_mm_c[c]  * W[r, k, c]
void cuda_auth_fold_w_packed_dual_1axis(std::span<const uint8_t> w_packed,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_emb_c,
                                        std::span<const ExtField> eq_mm_c,
                                        std::span<ExtField> out_emb_rd,
                                        std::span<ExtField> out_mm_rd,
                                        GpuLinBarCache* retain_mm_cache_opt = nullptr);

// Zero-H2D dual 1-axis fold reading directly from HBM-resident Tree-0 ST_W (Fp[R_cap * D * D]).
void cuda_auth_fold_w_dev_fp_dual_1axis(const Fp* d_st_w,
                                        uint32_t R_cap,
                                        uint32_t D,
                                        std::span<const ExtField> eq_emb_c,
                                        std::span<const ExtField> eq_mm_c,
                                        std::span<ExtField> out_emb_rd,
                                        std::span<ExtField> out_mm_rd,
                                        GpuLinBarCache* retain_mm_cache_opt = nullptr);

// Single-pass double-buffered 64 MiB pinned H2D dual 1-axis fold reading host-resident Tree-0 ST_W
// (Fp[R_cap * D * D]), used when model.W_packed has already been released to save host RAM.
void cuda_auth_fold_w_host_fp_dual_1axis(std::span<const Fp> w_fp,
                                         uint32_t R_cap,
                                         uint32_t D,
                                         std::span<const ExtField> eq_emb_c,
                                         std::span<const ExtField> eq_mm_c,
                                         std::span<ExtField> out_emb_rd,
                                         std::span<ExtField> out_mm_rd,
                                         GpuLinBarCache* retain_mm_cache_opt = nullptr);

// Fold the static weights once and write each used weight to its first operation in Tree 2.
// first_op uses the number of operations as the sentinel for an unused weight.
void cuda_auth_fold_w_to_tree2(const Fp* d_st_w,
                              std::span<const uint8_t> w_packed,
                              std::span<const Fp> w_fp,
                              uint32_t D,
                              std::span<const ExtField> eq_emb_c,
                              std::span<const ExtField> eq_mm_c,
                              std::span<ExtField> out_emb,
                              std::span<ExtField> out_mm,
                              std::span<const uint32_t> first_op,
                              GpuLinBarCache& cache,
                              std::span<const uint32_t> nonzero_blocks = {});

bool cuda_try_auth_fold_w_to_tree2(const Fp* d_st_w,
                                  std::span<const uint8_t> w_packed,
                                  std::span<const Fp> w_fp,
                                  uint32_t D,
                                  std::span<const ExtField> eq_emb_c,
                                  std::span<const ExtField> eq_mm_c,
                                  std::span<ExtField> out_emb,
                                  std::span<ExtField> out_mm,
                                  std::span<const uint32_t> first_op,
                                  GpuLinBarCache& cache,
                                  std::span<const uint32_t> nonzero_blocks = {});

// Worktree B (src/cuda/pools_stream.cu). Same fold and first_op convention,
// reading first_op.size() * D * D weights from the source at elem_offset.
// Uses resident codec bytes or bounded staging. False allows a CPU fallback.
bool cuda_auth_fold_w_to_tree2(const CompactFpRowSource& source,
                              size_t elem_offset,
                              uint32_t D,
                              std::span<const ExtField> eq_emb_c,
                              std::span<const ExtField> eq_mm_c,
                              std::span<ExtField> out_emb,
                              std::span<ExtField> out_mm,
                              std::span<const uint32_t> first_op,
                              GpuLinBarCache& cache,
                              std::span<const uint32_t> nonzero_blocks = {});

// Scan HBM-resident packed int20 ST_W blocks on GPU to collect verified non-zero block IDs.
bool cuda_scan_nonzero_w_blocks_dev(const uint8_t* d_w_packed,
                                    uint32_t R_cap,
                                    uint32_t D,
                                    std::vector<uint32_t>& nonzero_ids_out);

// Gather the device folds into operation order for the MatMul zerocheck.
bool cuda_retain_lin_mm_bars(const GpuLinBarCache& folds,
                            std::span<const uint32_t> src_X,
                            std::span<const uint32_t> wid,
                            uint32_t D,
                            uint64_t min_headroom_bytes,
                            GpuLinBarCache& bars);
bool cuda_register_lin_mm_bars(const GpuLinBarCache& bars,
                              std::span<const ExtField> u_bar,
                              std::span<const ExtField> w_bar,
                              ScopedGpuTreeDataCache& cache);

// Stream-fold 3D int32 tensor X[S_cap, T, D] over axis 1 with eq_t[T] -> out_sd[S_cap, D],
// optionally retaining d_x_bar on GPU inside retain_x_cache_opt.
void cuda_auth_fold_x_bar_b(std::span<const int32_t> x_src,
                            uint32_t S_cap,
                            uint32_t T,
                            uint32_t D,
                            std::span<const ExtField> eq_t,
                            std::span<ExtField> out_sd,
                            GpuLinBarCache* retain_x_cache_opt = nullptr,
                            std::span<const uint32_t> active_ids = {});

// Zero-H2D 1-axis fold reading directly from HBM-resident Tree-1 T1_X (Fp[S_cap * T * D]).
void cuda_auth_fold_x_bar_dev_fp_b(const Fp* d_x_fp,
                                   uint32_t S_cap,
                                   uint32_t T,
                                   uint32_t D,
                                   std::span<const ExtField> eq_t,
                                   std::span<ExtField> out_sd,
                                   GpuLinBarCache* retain_x_cache_opt = nullptr,
                                   std::span<const uint32_t> active_ids = {});

// Zero-H2D 2-axis fold reading directly from HBM-resident Tree-1 Fp tensor [A, B, C] over axes (1, 2).
void cuda_auth_fold_dev_fp_bc(const Fp* d_src_abc,
                              uint32_t A,
                              uint32_t B,
                              uint32_t C,
                              std::span<const ExtField> eq_b,
                              std::span<const ExtField> eq_c,
                              std::span<ExtField> out_a,
                              std::span<const uint32_t> active_ids = {});

// Zero-H2D 1-axis c-fold directly over HBM-resident Tree-1 Fp / I32_MOD_P tensor [A, B, C].
void cuda_auth_fold_dev_fp_c(const Fp* d_src_abc,
                             uint32_t A,
                             uint32_t B,
                             uint32_t C,
                             std::span<const ExtField> eq_c,
                             std::span<ExtField> out_ab,
                             std::span<const uint32_t> active_ids = {});

void cuda_auth_fold_dev_i32_c(const int32_t* d_src_abc,
                              uint32_t A,
                              uint32_t B,
                              uint32_t C,
                              std::span<const ExtField> eq_c,
                              std::span<ExtField> out_ab,
                              std::span<const uint32_t> active_ids = {});

// Batched zero-H2D 2-axis BusWiring fold sharing a single (eq_b, eq_c) upload and single sync.
struct BusWiringDevFoldTask {
    const void* d_src = nullptr;
    bool is_fp = false;
    uint32_t A = 0U;
    std::span<const uint32_t> active_ids;
    std::span<ExtField> out_a;
};
void cuda_auth_fold_bus_wiring_dev_batch(std::span<const BusWiringDevFoldTask> tasks,
                                         uint32_t B,
                                         uint32_t C,
                                         std::span<const ExtField> eq_b,
                                         std::span<const ExtField> eq_c);

// Compute T2_P_MM[i] = sum_k x_bar[src_X[i], k] * w_bar[wid[i], k] directly from GPU-cached x_bar & w_bar.
bool cuda_compute_lin_p_mm_from_cache(const GpuLinBarCache& cache,
                                      uint32_t I_mm,
                                      uint32_t D,
                                      std::span<const uint32_t> src_X,
                                      std::span<const uint32_t> wid,
                                      std::span<ExtField> out_p_mm,
                                      std::span<const uint32_t> active_mm_ids = {});

// Async handle for overlapping GPU T2_P_MM computation with CPU U_BAR / W_BAR / G_SLOT gather.
struct GpuLinPmmAsyncState {
    void* impl = nullptr;
    GpuLinPmmAsyncState() = default;
    GpuLinPmmAsyncState(const GpuLinPmmAsyncState&) = delete;
    GpuLinPmmAsyncState& operator=(const GpuLinPmmAsyncState&) = delete;
    ~GpuLinPmmAsyncState();
    void release() noexcept;
};

bool cuda_compute_lin_p_mm_from_cache_begin(const GpuLinBarCache& cache,
                                            uint32_t I_mm,
                                            uint32_t D,
                                            std::span<const uint32_t> src_X,
                                            std::span<const uint32_t> wid,
                                            std::span<ExtField> out_p_mm,
                                            GpuLinPmmAsyncState& state_out,
                                            std::span<const uint32_t> active_mm_ids = {});
void cuda_compute_lin_p_mm_from_cache_end(GpuLinPmmAsyncState& state);

// Fold GPU-cached x_bar[S_cap, D] over axis 1 with eq_k[D] -> out_x_tilde[S_cap].
bool cuda_fold_x_tilde_from_cache(const GpuLinBarCache& cache,
                                  uint32_t S_cap,
                                  uint32_t D,
                                  std::span<const ExtField> eq_k,
                                  std::span<ExtField> out_x_tilde,
                                  std::span<const uint32_t> active_ids = {});

// Fold GPU-cached w_bar[R_cap, D] over axis 1 with eq_k[D] -> out_wb_tilde[R_cap].
bool cuda_fold_wb_tilde_from_cache(const GpuLinBarCache& cache,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<ExtField> out_wb_tilde,
                                   std::span<const uint32_t> nonzero_blocks = {});

// Single-sync fused Tree 3 fold of both x_bar and w_bar from GPU cache.
bool cuda_fold_tree3_from_cache(const GpuLinBarCache& cache,
                                uint32_t S_cap,
                                uint32_t R_cap,
                                uint32_t D,
                                std::span<const ExtField> eq_k,
                                std::span<ExtField> out_x_tilde,
                                std::span<ExtField> out_wb_tilde,
                                std::span<const uint32_t> active_drawer_ids = {},
                                std::span<const uint32_t> nonzero_w_blocks = {});

// GPU fold X_logit_t_fold[t] = sum_{v=0}^{V_tok-1} eq_bv[v/D] * eq_lc[v%D] * X_sub[v/D, t, v%D] for X_sub[B_V, T, D].
// Returns false if free VRAM is too tight so caller can fall back to CPU.
bool cuda_auth_fold_x_logit_t(std::span<const int32_t> x_sub_btd,
                              uint32_t B_V,
                              uint32_t T,
                              uint32_t D,
                              uint32_t V_tok,
                              std::span<const ExtField> eq_bv,
                              std::span<const ExtField> eq_lc,
                              std::span<ExtField> out_t);

// Zero-H2D GPU fold X_logit_t_fold[t] directly from an HBM-resident Tree-1 Fp slice d_x_sub[B_V, T, D].
bool cuda_auth_fold_x_logit_t_dev_fp(const Fp* d_x_sub,
                                     uint32_t B_V,
                                     uint32_t T,
                                     uint32_t D,
                                     uint32_t V_tok,
                                     std::span<const ExtField> eq_bv,
                                     std::span<const ExtField> eq_lc,
                                     std::span<ExtField> out_t);

// GPU Phase-1 (c-rounds r = 0 .. l_D - 1) for ZC[18] (s4/attn_qk_tri contracted prover).
bool cuda_attn_qk_tri_phase1(uint32_t H,
                             uint32_t T,
                             uint32_t D,
                             std::span<const int32_t> q_hat,
                             std::span<const int32_t> k_attn,
                             std::span<const ExtField> eq_h,
                             std::span<const ExtField> eq_a,
                             std::span<const ExtField> eq_b,
                             const std::function<ExtField(uint32_t, const std::array<ExtField, 4>&)>& commit_round,
                             std::vector<ExtField>& qlo_out,
                             std::vector<ExtField>& qhi_out,
                             std::vector<ExtField>& kcur_out,
                             std::vector<ExtField>& krev_out);

struct GpuTree1FnPlanes {
    std::shared_ptr<Fp> rope;
    std::shared_ptr<Fp> swiglu;
    std::shared_ptr<Fp> attn_tri;
    std::shared_ptr<Fp> attn_diag;
};

bool cuda_pack_tree1(const StaticModelBundle& model,
                     const TokenizerSpec& tok,
                     const BatchWitnessBus& bus,
                     const OnlinePoolPlan& plan,
                     uint32_t prompt_len,
                     uint32_t response_len,
                     std::span<Fp> host_matrix,
                     std::vector<int32_t>& logits,
                     std::shared_ptr<void>& device_matrix,
                     GpuTree1FnPlanes& fn_planes);

// Worktree B (src/cuda/pools_stream.cu). Pack plan.tree1_layout in row-major
// order and return owned device segments in their native codecs, or as FP64.
// A successful call also returns the logits and function planes. False leaves
// the outputs unchanged so the caller can use the existing packing path.
bool cuda_pack_tree1_compact(const StaticModelBundle& model,
                             const TokenizerSpec& tok,
                             const BatchWitnessBus& bus,
                             const OnlinePoolPlan& plan,
                             uint32_t prompt_len,
                             uint32_t response_len,
                             std::vector<int32_t>& logits,
                             std::shared_ptr<const CompactFpRowSource>& source,
                             GpuTree1FnPlanes& fn_planes,
                             size_t device_budget = SIZE_MAX,
                             const detail::PoolsModelDescriptors* desc_opt = nullptr);

// Native slab and peak workspace needed before the Pool 2 weight fold completes.
size_t cuda_tree1_native_pack_vram_bytes(const TierConfig& tier, uint32_t T,
                                        const OnlinePoolPlan& plan);

struct Tree1ResidencyPlan {
    size_t native_bytes = 0;
    size_t device_budget = 0;
    size_t iop_workspace = 0;
    size_t post_fold_workspace = 0;
    size_t merkle_keep_bytes = 0;
    bool evict_weights_before_pack = false;
};

Tree1ResidencyPlan cuda_plan_tree1_residency(const TierConfig& tier, uint32_t T, const OnlinePoolPlan& plan,
                                            const RegimeParams& regime, size_t reclaimable_st_w_bytes);

struct AttnQkTriFoldedAb {
    bool complete = false;
    ExtField i_le;
    ExtField eq_ab;
    // Prefix already committed when the remaining b/a rounds move to the CPU.
    uint32_t b_rounds = 0;
    std::array<std::vector<ExtField>, 4> b_summary;
};

// With sufficient headroom, continue through the b- and a-rounds in the same
// device scratch and return the per-head endpoints. Otherwise return phase 1.
// A CPU tail after a device prefix receives the folded state and round counts.
bool cuda_attn_qk_tri_fold(uint32_t H,
                           uint32_t T,
                           uint32_t D,
                           std::span<const int32_t> q_hat,
                           std::span<const int32_t> k_attn,
                           std::span<const ExtField> eq_h,
                           std::span<const ExtField> eq_a,
                           std::span<const ExtField> eq_b,
                           const std::function<ExtField(uint32_t, const std::array<ExtField, 4>&)>& commit_round,
                           std::vector<ExtField>& qlo_out,
                           std::vector<ExtField>& qhi_out,
                           std::vector<ExtField>& kcur_out,
                           std::vector<ExtField>& krev_out,
                           AttnQkTriFoldedAb& ab);

}  // namespace cuda
#endif

}  // namespace archzkp
