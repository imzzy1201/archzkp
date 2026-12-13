#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace archzkp {

// Wire element codes for `.azkp_model` 44-table payloads
inline constexpr uint8_t AZKP_ELEM_I24_PACKED3 = 1U;
inline constexpr uint8_t AZKP_ELEM_I32_LE      = 2U;
inline constexpr uint8_t AZKP_ELEM_U32_LE      = 3U;
inline constexpr uint8_t AZKP_ELEM_U64_LE      = 4U;

// Exact unpack of 3-byte signed two's-complement little-endian weight (int20/int24)
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE int32_t unpack_i24_3bytes(const uint8_t* p) {
    const int32_t b0 = static_cast<int32_t>(p[0]);
    const int32_t b1 = static_cast<int32_t>(p[1]);
    const int32_t b2 = static_cast<int32_t>(static_cast<int8_t>(p[2]));
    return b0 + (b1 << 8) + (b2 * 65536);
}

// Exact integer floor(sqrt(x)) for all uint64_t x in [0, UINT64_MAX]
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE uint64_t isqrt_u64(uint64_t x) {
    if (x == 0ULL) return 0ULL;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(x)));
    if (r == 0ULL) r = 1ULL;
    while (r > x / r) {
        r = (r + x / r) >> 1U;
    }
    while ((r + 1ULL) <= x / (r + 1ULL)) {
        ++r;
    }
    return r;
}

// ============================================================================
// 1. TokenizerSpec (.azkp_tok) & StaticModelBundle (.azkp_model)
// ============================================================================

struct TokenizerSpec {
    uint32_t V_tok = 0;
    uint32_t D = 0;
    uint32_t B_tok = 0;
    uint32_t B_V = 0;
    uint32_t V_pad = 0;
    std::vector<uint8_t> valid_vocab;  // (V_pad,) 0/1
    std::vector<uint8_t> is_eos;       // (V_pad,) 0/1
    Digest256 tokenizer_digest{};

    static TokenizerSpec load_from_file(const std::string& path);

    // Canonical BLAKE2b-256(person="ARCHZKP_TOK_V1") digest matching compile_hf_model.py & archzkp-toy
    Digest256 compute_digest() const;

    void validate_for_tier(const TierConfig& tier) const;
    void validate_online_io(
        const std::vector<uint32_t>& prompt,
        const std::vector<uint32_t>& response,
        uint32_t max_new_tokens,
        const TierConfig& tier) const;

    // Protocol greedy argmax over valid_vocab[v] == 1 with smallest-index tie-breaking
    uint32_t greedy_select_token(const int32_t* logits_v_pad) const;
};

struct StaticModelBundle {
    std::string protocol_version;
    TierConfig tier;
    Digest256 tokenizer_digest{};

    // 44 static tables matching build_static_table_schema(tier) exact order
    std::vector<uint32_t> active_drawer;   // (S_cap,)
    std::vector<uint8_t>  W_packed;        // (R_cap * D * D * 3,) packed 3-byte signed LE (int20)

    std::vector<uint32_t> is_real_emb;     // (B_emb_max,)
    std::vector<uint32_t> dst_emb;         // (B_emb_max,)
    std::vector<uint32_t> emb_base;        // (B_emb_max,)

    std::vector<uint32_t> is_real_mm;      // (I_mm,)
    std::vector<uint32_t> src_X;           // (I_mm,)
    std::vector<uint32_t> acc_slot;        // (I_mm,)
    std::vector<uint32_t> wid;             // (I_mm,)

    std::vector<uint32_t> is_real_lin;     // (N_lin,)
    std::vector<uint32_t> dst_lin;         // (N_lin,)
    std::vector<uint32_t> res_en;          // (N_lin,)
    std::vector<uint32_t> src_res;         // (N_lin,)
    std::vector<uint32_t> fanin_lin;       // (N_lin,)
    std::vector<int32_t>  beta;            // (N_lin * D,)

    std::vector<uint32_t> is_real_norm;    // (B_norm,)
    std::vector<uint32_t> src_norm;        // (B_norm,)
    std::vector<uint32_t> dst_norm;        // (B_norm,)
    std::vector<uint32_t> grp_id;          // (B_norm,)
    std::vector<uint32_t> valid_norm_col;  // (B_norm * D,)
    std::vector<int32_t>  gamma;           // (B_norm * D,)

    std::vector<uint32_t> b_grp;           // (G_norm,)
    std::vector<uint32_t> pivot_norm;      // (G_norm,)
    std::vector<uint32_t> count_norm;      // (G_norm,)
    std::vector<uint32_t> eff_dim;         // (G_norm,)
    std::vector<uint32_t> m_dim;           // (G_norm,)
    std::vector<uint64_t> eps_scaled;      // (G_norm,)
    std::vector<uint64_t> num_scale;       // (G_norm,)

    std::vector<uint32_t> is_real_rope;    // (B_rope,)
    std::vector<uint32_t> src_rope;        // (B_rope,)
    std::vector<uint32_t> dst_rope;        // (B_rope,)
    std::vector<uint32_t> rope_amp;        // (B_rope,)
    std::vector<uint32_t> Omega;           // (B_rope * (D / 2),)

    std::vector<uint32_t> is_real_swiglu;  // (B_swiglu,)
    std::vector<uint32_t> src_gate;        // (B_swiglu,)
    std::vector<uint32_t> src_up;          // (B_swiglu,)
    std::vector<uint32_t> dst_swiglu;      // (B_swiglu,)

    std::vector<uint32_t> is_real_attn;    // (B_attn,)
    std::vector<uint32_t> src_Q;           // (B_attn,)
    std::vector<uint32_t> src_K;           // (B_attn,)
    std::vector<uint32_t> src_V;           // (B_attn,)
    std::vector<uint32_t> dst_O;           // (B_attn,)
    std::vector<uint32_t> q_scale;         // (B_attn,)
    std::vector<uint32_t> W_swa;           // (B_attn,)

    // Stream-loads `.azkp_model` directly into member vectors (peak RAM = 1x W_packed)
    static StaticModelBundle load_from_file(const std::string& path);

    // Validates all 44 tables, tokenizer digest match, and Phase-1 DAG/pivot/SSA invariants
    void validate(const TokenizerSpec& tok) const;

    // Fast structural/routing validation (checks all 44 sizes & 43 metadata tables, skips 24GB W int20 scan)
    void validate_metadata(const TokenizerSpec& tok) const;

    int32_t w_at(uint32_t block_id, uint32_t r, uint32_t c) const noexcept {
        const size_t D = tier.D;
        const size_t idx = (static_cast<size_t>(block_id) * D * D + static_cast<size_t>(r) * D + c) * 3ULL;
        return unpack_i24_3bytes(W_packed.data() + idx);
    }
};

// ============================================================================
// 2. Execution Schedule & DAG Wave Decomposition
// ============================================================================

enum class OpKind : uint8_t {
    NONE = 0,
    EMB = 1,
    LIN = 2,
    NORM_SLOT = 3,
    ROPE = 4,
    SWIGLU = 5,
    ATTN = 6,
};

struct DagWave {
    std::vector<uint32_t> emb_slots;
    std::vector<uint32_t> lin_slots;
    std::vector<uint32_t> norm_groups;
    std::vector<uint32_t> norm_slots;
    std::vector<uint32_t> rope_slots;
    std::vector<uint32_t> swiglu_slots;
    std::vector<uint32_t> attn_slots;
};

struct CompiledSchedule {
    std::vector<uint32_t> ordered_active_drawers;     // ascending active drawers > 0
    std::vector<OpKind>   op_kind_by_drawer;          // (S_cap,)
    std::vector<uint32_t> op_idx_by_drawer;           // (S_cap,)

    // CSR index of active LinearPool micro-ops per linear slot u in [0, N_lin)
    std::vector<uint32_t> lin_mm_offsets;             // (N_lin + 1,)
    std::vector<uint32_t> lin_mm_src_x;               // (active_mm,)
    std::vector<uint32_t> lin_mm_wid;                 // (active_mm,)

    // CSR index of active RMSNorm slots per group g in [0, G_norm)
    std::vector<uint32_t> norm_grp_offsets;           // (G_norm + 1,)
    std::vector<uint32_t> norm_grp_slots;             // (active_norm,)

    // Parallel topological waves derived purely from the compiled static DAG
    std::vector<DagWave>  waves;

    static CompiledSchedule build(const StaticModelBundle& model);
};

// ============================================================================
// 3. Generation Result & Batch Witness Bus
// ============================================================================

struct GenerationResult {
    std::vector<uint32_t> response_tokens;
    std::vector<int32_t>  checked_logits;   // (response_tokens.size() * V_pad)
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_sec = 0.0;
};

struct BatchWitnessBus {
    uint32_t T = 0;
    uint32_t K_pad = 0;
    uint32_t P_len = 0;
    uint32_t R_len = 0;
    bool has_aux_tables = false;

    std::vector<uint32_t> tok;     // (T,)
    std::vector<uint32_t> q_tok;   // (T,)
    std::vector<uint32_t> r_tok;   // (T,)
    std::vector<uint32_t> mu_chk;  // (T,)
    std::vector<uint32_t> win;     // (T,)

    // Global Activation Bus X[S_cap, T, D]
    std::vector<int32_t>  X;       // (S_cap * T * D,)

    // Step 1: EmbedPool & Greedy
    std::vector<uint32_t> wid_emb;       // (B_emb_max * T,)
    std::vector<int32_t>  Y_emb;         // (B_emb_max * T * D,)
    std::vector<int32_t>  Z_logit;       // (T * V_pad,)
    std::vector<int32_t>  z_star;        // (T,)
    std::vector<int64_t>  delta_greedy;  // (T * V_pad,)

    // Step 2: LinearPool (populated when has_aux_tables == true)
    std::vector<int64_t>  Acc_lin;  // (N_lin * T * D,)
    std::vector<int32_t>  Q_lin;    // (N_lin * T * D,)
    std::vector<int32_t>  Res_lin;  // (N_lin * T * D,)
    std::vector<int64_t>  Z_lin;    // (N_lin * T * D,)
    std::vector<int32_t>  Y_lin;    // (N_lin * T * D,)

    // Step 3A: PointwisePool - RMSNorm
    std::vector<int32_t>  U_norm;      // (B_norm * T * D,)
    std::vector<int32_t>  U_eff;       // (B_norm * T * D,)
    std::vector<uint64_t> sigma_part;  // (B_norm * T,)
    std::vector<uint64_t> Sigma_grp;   // (G_norm * T,)
    std::vector<uint64_t> sigma_grp;   // (G_norm * T,)
    std::vector<uint64_t> h_half;      // (G_norm * T,)
    std::vector<uint64_t> b_odd;       // (G_norm * T,)
    std::vector<uint64_t> r_inv;       // (G_norm * T,)
    std::vector<uint64_t> rem_inv;     // (G_norm * T,)
    std::vector<uint64_t> r_slot;      // (B_norm * T,)
    std::vector<int32_t>  N_mid;       // (B_norm * T * D,)
    std::vector<int32_t>  Y_norm;      // (B_norm * T * D,)

    // Step 3B: PointwisePool - RoPE
    std::vector<int32_t>  U_rope;   // (B_rope * T * D,)
    std::vector<uint32_t> q_rot;    // (B_rope * T * (D/2),)
    std::vector<uint32_t> phi_rot;  // (B_rope * T * (D/2),)
    std::vector<uint32_t> lo_rot;   // (B_rope * T * (D/2),)
    std::vector<int32_t>  c_raw;    // (B_rope * T * (D/2),)
    std::vector<int32_t>  s_raw;    // (B_rope * T * (D/2),)
    std::vector<int32_t>  c_rot;    // (B_rope * T * (D/2),)
    std::vector<int32_t>  s_rot;    // (B_rope * T * (D/2),)
    std::vector<int32_t>  Y_rope;   // (B_rope * T * D,)

    // Step 3C: PointwisePool - SwiGLU
    std::vector<int32_t>  U_gate;    // (B_swiglu * T * D,)
    std::vector<int32_t>  V_up;      // (B_swiglu * T * D,)
    std::vector<int32_t>  S_silu;    // (B_swiglu * T * D,)
    std::vector<int32_t>  Y_swiglu;  // (B_swiglu * T * D,)

    // Step 4: AttentionPool
    std::vector<int32_t>  Q_attn;    // (B_attn * T * D,)
    std::vector<int32_t>  K_attn;    // (B_attn * T * D,)
    std::vector<int32_t>  V_attn;    // (B_attn * T * D,)
    std::vector<int32_t>  Q_hat;     // (B_attn * T * D,)
    std::vector<uint32_t> M_win;     // (B_attn * T * T,)
    std::vector<uint32_t> b_out;     // (B_attn * T * T,)
    std::vector<uint32_t> d_in;      // (B_attn * T * T,)
    std::vector<uint32_t> d_out;     // (B_attn * T * T,)
    std::vector<int64_t>  S_qk;      // (B_attn * T * T,)
    std::vector<int64_t>  r_qk;      // (B_attn * T * T,)
    std::vector<int64_t>  m_max;     // (B_attn * T,)
    std::vector<uint32_t> j_peak;    // (B_attn * T,)
    std::vector<int64_t>  u_diff;    // (B_attn * T * T,)
    std::vector<uint32_t> b_big;     // (B_attn * T * T,)
    std::vector<uint32_t> u_idx;     // (B_attn * T * T,)
    std::vector<int64_t>  d_big;     // (B_attn * T * T,)
    std::vector<uint32_t> raw_exp;   // (B_attn * T * T,)
    std::vector<uint32_t> m_keep;    // (B_attn * T * T,)
    std::vector<uint32_t> E_attn;    // (B_attn * T * T,)
    std::vector<int64_t>  Z_attn;    // (B_attn * T,)
    std::vector<int64_t>  Acc_attn;  // (B_attn * T * D,)
    std::vector<int32_t>  O_attn;    // (B_attn * T * D,)
    std::vector<uint64_t> rem_attn;  // (B_attn * T * D,)
};

// ============================================================================
// 4. C++20 CPU Reference VM API
// ============================================================================

GenerationResult generate_greedy_cpu(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens);

BatchWitnessBus run_batch_witness_cpu(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    bool materialize_aux_tables = true);

// ============================================================================
// 5. CUDA Dense Batch Witness Engine & H100 3x3 u8/s8 PTX IMMA Frontend
// ============================================================================

enum class CudaLinearKernelMode : uint8_t {
    DENSE_SCALAR = 0,  // Branchless exact int64 dense CUDA engine
    PTX_IMMA_3X3 = 1,  // H100 sm_90a 3x3 mixed u8/s8 PTX IMMA Tensor Core frontend
};

bool cuda_vm_available();

class CudaVmEngine {
public:
    CudaVmEngine(
        const StaticModelBundle& model,
        const TokenizerSpec& tok,
        uint32_t max_seq_len = 2048U);
    ~CudaVmEngine();

    CudaVmEngine(const CudaVmEngine&) = delete;
    CudaVmEngine& operator=(const CudaVmEngine&) = delete;

    // Autoregressive greedy generation on GPU (supports both DENSE_SCALAR and PTX_IMMA_3X3)
    GenerationResult generate_greedy(
        const std::vector<uint32_t>& prompt,
        uint32_t max_new_tokens,
        CudaLinearKernelMode mode = CudaLinearKernelMode::PTX_IMMA_3X3);

    // Constant-shape branchless full-container CUDA batch witness execution
    BatchWitnessBus run_batch_witness(
        const std::vector<uint32_t>& prompt,
        const std::vector<uint32_t>& response,
        uint32_t max_new_tokens,
        CudaLinearKernelMode mode = CudaLinearKernelMode::DENSE_SCALAR,
        bool materialize_aux_tables = true);

    // Standalone unit-test hook for verifying 3x3 mixed u8/s8 PTX IMMA matmul bit-exactness
    static void test_imma_gemm_exact(
        const int32_t* A_int24_row_major,      // (M, K)
        const uint8_t* B_int20_packed3_rm,     // (K, N, 3)
        int64_t* C_out_i64,                    // (M, N)
        uint32_t M,
        uint32_t N,
        uint32_t K);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace archzkp
