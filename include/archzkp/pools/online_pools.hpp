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
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace archzkp {

// Binary container magic header for serialized InferenceProof payloads
inline constexpr char AZKP_INFER_MAGIC[8] = {'A', 'Z', 'K', 'P', 'I', 'N', '0', '1'};

// Fixed count of Gruen ZeroChecks & LogUp-GKRs in the online 4-pool protocol
inline constexpr size_t NUM_ONLINE_ZEROCHECKS = 24;
inline constexpr size_t NUM_ONLINE_LOGUPS = 13;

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

    // Pre-challenge LogUp-GKR Multiplicity Columns
    T1_M_EMB = 48,
    T1_M_LIN_SRC_X = 49,
    T1_M_LIN_WID = 50,
    T1_M_LIN_SLOT = 51,
    T1_M_NORM_GRP = 52,
    T1_M_ATTN_PEAK = 53,
    T1_M_BUS_READS = 54,
    T1_M_U16 = 55,
    T1_M_U12 = 56,
    T1_M_U8 = 57,
    T1_M_FN = 58,

    T1_NUM_DIRECT_TABLES = 59,
};

// Packed T_u16 slices inside Tree 1 U16_CHUNK[*]
enum U16SliceId : uint32_t {
    // Step 1: Greedy
    U16_GREEDY_DG_L0 = 0,

    // Step 2: LinearPool Q_lin (SatRoundShift12) & Y_lin (ClampInt24)
    U16_LIN_Q_YLO = 1,
    U16_LIN_Q_D0 = 2,
    U16_LIN_Q_D1 = 3,
    U16_LIN_Q_D2 = 4,
    U16_LIN_Y_LO = 5,
    U16_LIN_Y_D0 = 6,
    U16_LIN_Y_D1 = 7,

    // Step 3A: RMSNorm 3D (N_mid, Y_norm) & 2D (isqrt, h_half, r_inv, rem_inv)
    U16_NORM_NM_YLO = 8,
    U16_NORM_NM_D0 = 9,
    U16_NORM_NM_D1 = 10,
    U16_NORM_NM_D2 = 11,
    U16_NORM_YN_YLO = 12,
    U16_NORM_YN_D0 = 13,
    U16_NORM_YN_D1 = 14,
    U16_NORM_SG_L0 = 15,
    U16_NORM_SG_L1 = 16,
    U16_NORM_SGM1_L0 = 17,
    U16_NORM_SGM1_L1 = 18,
    U16_NORM_RS_L0 = 19,
    U16_NORM_RS_L1 = 20,
    U16_NORM_GS_L0 = 21,
    U16_NORM_GS_L1 = 22,
    U16_NORM_HH_L0 = 23,
    U16_NORM_HH_L1 = 24,
    U16_NORM_RI_L0 = 25,
    U16_NORM_RI_L1 = 26,
    U16_NORM_RM_L0 = 27,
    U16_NORM_RM_L1 = 28,
    U16_NORM_GI_L0 = 29,
    U16_NORM_GI_L1 = 30,

    // Step 3B: RoPE
    U16_ROPE_Y_LO = 31,
    U16_ROPE_QROT_LO = 32,
    U16_ROPE_PHI = 33,
    U16_ROPE_LOROT = 34,
    U16_ROPE_CR_LO = 35,
    U16_ROPE_SR_LO = 36,
    U16_ROPE_YE_D0 = 37,
    U16_ROPE_YE_D1 = 38,
    U16_ROPE_YO_D0 = 39,
    U16_ROPE_YO_D1 = 40,

    // Step 3C: SwiGLU
    U16_SWI_X_LO = 41,
    U16_SWI_SD0 = 42,
    U16_SWI_SD1 = 43,
    U16_SWI_YLO = 44,
    U16_SWI_D0 = 45,
    U16_SWI_D1 = 46,

    // Step 4: AttentionPool (3D, Tri, Diag, Row)
    U16_ATTN_QH_YLO = 47,
    U16_ATTN_QH_D0 = 48,
    U16_ATTN_QH_D1 = 49,
    U16_ATTN_OA_YLO = 50,
    U16_ATTN_RA_L0 = 51,
    U16_ATTN_RA_L1 = 52,
    U16_ATTN_RG_L0 = 53,
    U16_ATTN_RG_L1 = 54,
    U16_ATTN_DIN_L0 = 55,
    U16_ATTN_DOUT_L0 = 56,
    U16_ATTN_SQK_L0 = 57,
    U16_ATTN_SQK_L1 = 58,
    U16_ATTN_SQK_L2 = 59,
    U16_ATTN_UIDX = 60,
    U16_ATTN_DBIG_L0 = 61,
    U16_ATTN_DBIG_L1 = 62,
    U16_ATTN_DBIG_L2 = 63,
    U16_ATTN_SQKD_L0 = 64,
    U16_ATTN_SQKD_L1 = 65,
    U16_ATTN_SQKD_L2 = 66,
    U16_ATTN_UIDX_D = 67,
    U16_ATTN_DBIGD_L0 = 68,
    U16_ATTN_DBIGD_L1 = 69,
    U16_ATTN_DBIGD_L2 = 70,
    U16_ATTN_DPK_L0 = 71,

    NUM_U16_SLICES = 72,
};

// Packed T_u12 slices inside Tree 1 U12_CHUNK[*]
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

// Packed T_u8 slices inside Tree 1 U8_CHUNK[*]
enum U8SliceId : uint32_t {
    U8_GREEDY_DG_L1 = 0,
    U8_LIN_Q_YHI = 1,
    U8_LIN_Y_HI = 2,
    U8_NORM_NM_YHI = 3,
    U8_NORM_YN_YHI = 4,
    U8_ROPE_Y_HI = 5,
    U8_ROPE_QROT_HI = 6,
    U8_SWI_YHI = 7,
    U8_SWI_D2 = 8,
    U8_ATTN_QH_YHI = 9,
    U8_ATTN_OA_YHI = 10,
    U8_ATTN_RA_L2 = 11,
    U8_ATTN_RG_L2 = 12,
    U8_ATTN_DIN_L1 = 13,
    U8_ATTN_DOUT_L1 = 14,
    U8_ATTN_DPK_L1 = 15,

    NUM_U8_SLICES = 16,
};

// Packed T_fn (idx, val) lookup slices inside Tree 1 FN_IDX_CHUNK[*] & FN_VAL_CHUNK[*]
enum FnSliceId : uint32_t {
    FN_SWI_SILU = 0,
    FN_ROPE_COS = 1,
    FN_ROPE_SIN = 2,
    FN_ATTN_EXP_TRI = 3,
    FN_ATTN_EXP_DIAG = 4,

    NUM_FN_SLICES = 5,
};

// Tree 2: Round-1 Challenge-Dependent ExtField Master Tree (28 tables)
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

    NUM_TREE2_TABLES = 29,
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
    FlatPackPlan fn_plan;

    // Starting Tree 1 table IDs for each packed chunk group
    uint32_t t1_u16_base = 0;
    uint32_t t1_u12_base = 0;
    uint32_t t1_u8_base = 0;
    uint32_t t1_fn_idx_base = 0;
    uint32_t t1_fn_val_base = 0;
    uint32_t t1_total_tables = 0;

    std::array<OnlineZcShapeMeta, NUM_ONLINE_ZEROCHECKS> zc_metas;
    std::array<OnlineLogUpShapeMeta, NUM_ONLINE_LOGUPS> logup_metas;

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
    std::vector<LogUpGkrProof> logup_proofs;  // Exactly NUM_ONLINE_LOGUPS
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
                                    bool prefer_cuda = true);

void verify_online_pools(const PublicStaticCommitment& replica_cm,
                         const TokenizerSpec& tok,
                         const std::vector<uint32_t>& prompt,
                         const std::vector<uint32_t>& response,
                         const OnlinePoolsProof& proof,
                         const RegimeParams& regime,
                         Transcript& tr,
                         std::optional<uint32_t> max_new_tokens_opt = std::nullopt);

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
                           std::span<ExtField> out_a);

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

// GPU fused SatRoundShift12 witness limb generator (chunked, exact int64 arithmetic).
void cuda_sat_round_shift12_witness(std::span<const int64_t> acc_signed,
                                    std::span<Fp> y_lo_out,
                                    std::span<Fp> y_hi_out,
                                    std::span<Fp> r_out,
                                    std::span<Fp> s_out,
                                    std::span<Fp> d0_out,
                                    std::span<Fp> d1_out,
                                    std::span<Fp> d2_out);

// GPU range/LUT histogram accumulator into uint64_t counts[num_bins].
void cuda_accumulate_histogram_fp(std::span<const Fp> values,
                                  uint32_t num_bins,
                                  std::span<uint64_t> counts_in_out);

}  // namespace cuda
#endif

}  // namespace archzkp
