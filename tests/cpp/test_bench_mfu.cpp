#include "archzkp/protocol/protocol.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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

// ============================================================================
// 1. Hardware Specs & Telemetry (GPU Auto-Detection, VRAM, Host VmHWM)
// ============================================================================

struct HardwareSpec {
    std::string gpu_name = "CPU-only (H100 SXM5 reference)";
    bool has_cuda = false;
    double peak_int8_tops = 1978.9;    // H100/H200 SXM5 dense INT8 Tensor Core TOPS
    double peak_bf16_tflops = 989.45;  // H100/H200 SXM5 dense BF16 Tensor Core TFLOPS
    double peak_hbm_gbs = 3350.0;      // H100 SXM5: 3,350 GB/s; H200 SXM: 4,800 GB/s
    double peak_fp_gops = 2230.0;      // H100 SXM5 Goldilocks field ALU G-Fp-Op/s
};

HardwareSpec detect_hardware_spec() {
    HardwareSpec spec;
#if defined(ARCHZKP_CUDA_ENABLED)
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            dev = 0;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            spec.has_cuda = true;
            spec.gpu_name = prop.name;
            if (spec.gpu_name.find("H200") != std::string::npos) {
                spec.peak_hbm_gbs = 4800.0;
            } else {
                spec.peak_hbm_gbs = 3350.0;
            }
        }
    }
#endif
    return spec;
}

double query_used_vram_gib() noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
        return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

double query_total_vram_gib() noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

double query_host_vmhwm_gib() noexcept {
#if !defined(_WIN32)
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            if (iss >> kb) {
                return static_cast<double>(kb) / (1024.0 * 1024.0);
            }
            break;
        }
    }
#endif
    return 0.0;
}

double bytes_to_mib(size_t b) noexcept {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

// ============================================================================
// 2. Hardware-Normalized Utilization Calculator (MFU / IMMA-HFU / MBU / ZKP-MFU)
// ============================================================================

struct ModelActiveCounts {
    uint64_t active_mm = 0;
    uint64_t active_lin = 0;
    uint64_t active_attn = 0;
    uint64_t active_norm = 0;
    uint64_t active_rope = 0;
    uint64_t active_swiglu = 0;
    uint64_t active_emb = 0;
    uint64_t active_drawers = 0;
};

ModelActiveCounts count_model_active(const StaticModelBundle& m) noexcept {
    ModelActiveCounts c;
    for (uint32_t v : m.is_real_mm) c.active_mm += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_lin) c.active_lin += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_attn) c.active_attn += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_norm) c.active_norm += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_rope) c.active_rope += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_swiglu) c.active_swiglu += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.is_real_emb) c.active_emb += (v != 0U) ? 1ULL : 0ULL;
    for (uint32_t v : m.active_drawer) c.active_drawers += (v != 0U) ? 1ULL : 0ULL;
    return c;
}

struct PrefillMetrics {
    double ms = 0.0;
    double tok_per_s = 0.0;
    double model_mfu_pct = 0.0;
    double imma_hfu_pct = 0.0;
};

struct DecodeMetrics {
    double ms = 0.0;
    double tok_per_s = 0.0;
    double model_mfu_pct = 0.0;
    double imma_hfu_pct = 0.0;
    double mbu_pct = 0.0;
};

struct BatchWitnessMetrics {
    double ms = 0.0;
    double container_imma_hfu_pct = 0.0;
    double model_mfu_pct = 0.0;
};

struct ProveMetrics {
    double prove_s = 0.0;
    double s_per_r_tok = 0.0;
    double s_per_l_tok = 0.0;
    double proof_mib = 0.0;
    double total_gfp_ops = 0.0;
    double achieved_gfp_ops_per_s = 0.0;
    double zkp_mfu_pct = 0.0;
};

PrefillMetrics compute_prefill_metrics(const TierConfig& tier,
                                       const ModelActiveCounts& cnt,
                                       uint32_t prompt_len,
                                       double prefill_ms,
                                       const HardwareSpec& hw) noexcept {
    PrefillMetrics out;
    out.ms = prefill_ms;
    if (prefill_ms <= 0.0 || prompt_len == 0U) {
        return out;
    }
    const double sec = prefill_ms * 1e-3;
    const double D = static_cast<double>(tier.D);
    const double P = static_cast<double>(prompt_len);
    const double linear_ops = 2.0 * static_cast<double>(cnt.active_mm) * D * D * P;
    const double attn_ops = 2.0 * static_cast<double>(cnt.active_attn) * P * (P + 1.0) * D;
    const double model_ops = linear_ops + attn_ops;
    // 3x3 mixed u8/s8 PTX IMMA executes 9 INT8 IMMA slices per int24 x int20 MAC.
    const double imma_ops = 9.0 * linear_ops;

    out.tok_per_s = P / sec;
    out.model_mfu_pct = 100.0 * (model_ops / sec) / (hw.peak_bf16_tflops * 1e12);
    out.imma_hfu_pct = 100.0 * (imma_ops / sec) / (hw.peak_int8_tops * 1e12);
    return out;
}

DecodeMetrics compute_decode_metrics(const TierConfig& tier,
                                     const ModelActiveCounts& cnt,
                                     uint32_t prompt_len,
                                     uint32_t resp_len,
                                     double decode_ms,
                                     const HardwareSpec& hw) noexcept {
    DecodeMetrics out;
    out.ms = decode_ms;
    if (decode_ms <= 0.0 || resp_len == 0U) {
        return out;
    }
    const double sec = decode_ms * 1e-3;
    const double D = static_cast<double>(tier.D);
    const uint32_t decode_steps = (resp_len > 1U) ? (resp_len - 1U) : 0U;
    out.tok_per_s = static_cast<double>(resp_len) / sec;
    if (decode_steps == 0U) {
        return out;
    }

    const double linear_ops = 2.0 * static_cast<double>(cnt.active_mm) * D * D * static_cast<double>(decode_steps);
    double attn_ops = 0.0;
    double kv_bytes = 0.0;
    for (uint32_t s = 0; s < decode_steps; ++s) {
        const double kv_len = static_cast<double>(prompt_len + 1U + s);
        attn_ops += 4.0 * static_cast<double>(cnt.active_attn) * kv_len * D;
        kv_bytes += 2.0 * static_cast<double>(cnt.active_attn) * kv_len * D * 4.0;
    }
    const double model_ops = linear_ops + attn_ops;
    const double imma_ops = 9.0 * linear_ops;
    // Active weights read once per decode step: 3-byte packed int20 weights.
    const double weight_bytes =
        static_cast<double>(decode_steps) * static_cast<double>(cnt.active_mm) * D * D * 3.0;
    const double total_bytes = weight_bytes + kv_bytes;

    out.model_mfu_pct = 100.0 * (model_ops / sec) / (hw.peak_bf16_tflops * 1e12);
    out.imma_hfu_pct = 100.0 * (imma_ops / sec) / (hw.peak_int8_tops * 1e12);
    out.mbu_pct = 100.0 * (total_bytes / sec) / (hw.peak_hbm_gbs * 1e9);
    return out;
}

BatchWitnessMetrics compute_batch_witness_metrics(const TierConfig& tier,
                                                  const ModelActiveCounts& cnt,
                                                  const SessionDims& sdims,
                                                  double bw_ms,
                                                  const HardwareSpec& hw) noexcept {
    BatchWitnessMetrics out;
    out.ms = bw_ms;
    if (bw_ms <= 0.0) {
        return out;
    }
    const double sec = bw_ms * 1e-3;
    const double D = static_cast<double>(tier.D);
    const double T = static_cast<double>(sdims.T);
    const double L = static_cast<double>(sdims.L_seq);

    // Full constant-shape container executes all I_mm micro-ops across T tokens via 3x3 IMMA.
    const double container_imma_ops = 9.0 * (2.0 * static_cast<double>(tier.I_mm) * D * D) * T;
    // Useful model ops over the L_seq active sequence positions.
    const double model_linear_ops = 2.0 * static_cast<double>(cnt.active_mm) * D * D * L;
    const double model_attn_ops = 2.0 * static_cast<double>(cnt.active_attn) * L * (L + 1.0) * D;
    const double model_ops = model_linear_ops + model_attn_ops;

    out.container_imma_hfu_pct = 100.0 * (container_imma_ops / sec) / (hw.peak_int8_tops * 1e12);
    out.model_mfu_pct = 100.0 * (model_ops / sec) / (hw.peak_bf16_tflops * 1e12);
    return out;
}

double estimate_tree_ntt_fp_ops(const JointMatrixLayout& lay) noexcept {
    // Radix-2 butterfly: 1 mul + 2 add/sub = 3 Fp-ops for Fp, 9 Fp-ops for ExtField (Fp^3).
    // Half-size butterflies = 0.5 * N * log2(N) -> 1.5 * N * log2(N) Fp-ops per Fp NTT.
    const double elem_scale = lay.is_ext ? 3.0 : 1.0;
    const double k_ops =
        1.5 * static_cast<double>(lay.k_msg) * static_cast<double>(lay.log2_k_msg);
    const uint64_t eff_n_code =
        (lay.n_code > 0ULL) ? lay.n_code : (lay.k_msg * static_cast<uint64_t>(lay.rate_inv));
    const double log2_n = std::log2(static_cast<double>(std::max<uint64_t>(eff_n_code, 2ULL)));
    const double n_ops = 1.5 * static_cast<double>(eff_n_code) * log2_n;
    double total = static_cast<double>(lay.m_rows) * (k_ops + n_ops) * elem_scale;
    if (lay.has_periodic_mask && lay.k_zk > 1ULL && lay.n_zk_code > 1ULL) {
        const double log2_kzk = std::log2(static_cast<double>(lay.k_zk));
        const double log2_nzk = std::log2(static_cast<double>(lay.n_zk_code));
        total += 4.5 * (static_cast<double>(lay.k_zk) * log2_kzk +
                        static_cast<double>(lay.n_zk_code) * log2_nzk);
    }
    return total;
}

double estimate_code_switch_fp_ops(const JointMatrixLayout& lay, const RegimeParams& rp) noexcept {
    // Row folding q_row^T * A_data: Fp*Ext MAC = 6 Fp-ops, Ext*Ext MAC = 18 Fp-ops.
    const double mac_ops = lay.is_ext ? 18.0 : 6.0;
    double total = static_cast<double>(lay.m_rows) * static_cast<double>(lay.k_data) * mac_ops;

    // Use the layout's actual rate_inv, k_msg, n_code, and rate-specific q_pcs_for_rate(rate_inv).
    const uint32_t rate_inv = (lay.rate_inv >= 2U) ? lay.rate_inv : rp.rate_inv_for(lay.is_online_rate);
    const uint64_t eff_n_code =
        (lay.n_code > 0ULL) ? lay.n_code : (lay.k_msg * static_cast<uint64_t>(rate_inv));
    const uint32_t q_pcs = rp.q_pcs_for_rate(rate_inv);

    // Blinding row B_0 ExtField RS NTT of size (k_msg -> n_code).
    const double log_k0 = std::log2(static_cast<double>(std::max<uint64_t>(lay.k_msg, 2ULL)));
    const double log_n0 = std::log2(static_cast<double>(std::max<uint64_t>(eff_n_code, 2ULL)));
    total += 4.5 * (static_cast<double>(lay.k_msg) * log_k0 +
                    static_cast<double>(eff_n_code) * log_n0);
    // Sampled column opening linear checks across m_rows at q_pcs columns.
    total += static_cast<double>(q_pcs) * static_cast<double>(lay.m_rows) * mac_ops;

    // Recursive code-switch folding NTTs over ExtField using actual lay.rate_inv.
    uint64_t k_cur = lay.k_msg;
    while (k_cur > static_cast<uint64_t>(rp.code_switch_base_limit)) {
        k_cur /= static_cast<uint64_t>(rp.code_switch_fold);
        const uint64_t n_cur = k_cur * static_cast<uint64_t>(rate_inv);
        const double log_k = std::log2(static_cast<double>(std::max<uint64_t>(k_cur, 2ULL)));
        const double log_n = std::log2(static_cast<double>(std::max<uint64_t>(n_cur, 2ULL)));
        total += 4.5 * (static_cast<double>(k_cur) * log_k + static_cast<double>(n_cur) * log_n);
        total += static_cast<double>(q_pcs) * static_cast<double>(rp.code_switch_fold + 1U) * 18.0;
    }
    return total;
}

double estimate_online_iop_fp_ops(const OnlinePoolPlan& plan) noexcept {
    double fp_ops = 0.0;
    // 24 Gruen ZeroCheck sumchecks.
    for (const auto& zc : plan.zc_metas) {
        const double domain = std::ldexp(1.0, static_cast<int>(zc.num_vars));
        // 2 * domain total fold work across rounds, ~(degree + 1) * 12 Fp-ops per ExtField step.
        fp_ops += 2.0 * domain * static_cast<double>(zc.degree + 1U) * 12.0;
    }

    // 10 LogUp-GKR binary-tree sumchecks + LogUp* pushforward lu_fn.
    auto add_logup_ops = [&](const OnlineLogUpShapeMeta& lu) {
        double gates = 2.0 * std::ldexp(1.0, static_cast<int>(lu.table_log2_size));
        for (uint32_t ql : lu.query_log2_sizes) {
            gates += 2.0 * std::ldexp(1.0, static_cast<int>(ql));
        }
        fp_ops += gates * 36.0;
    };
    for (const auto& lu : plan.logup_metas) {
        add_logup_ops(lu);
    }
    add_logup_ops(plan.lu_fn_meta);
    return fp_ops;
}

double estimate_online_zkp_fp_ops(const OnlinePoolPlan& plan, const RegimeParams& rp) noexcept {
    double fp_ops = 0.0;
    // 1. Online RS encoding NTTs for Trees 1, 2, 3 (Tree 0 is cached offline).
    fp_ops += estimate_tree_ntt_fp_ops(plan.tree1_layout);
    fp_ops += estimate_tree_ntt_fp_ops(plan.tree2_layout);
    fp_ops += estimate_tree_ntt_fp_ops(plan.tree3_layout);

    // 2. Gruen ZeroChecks + LogUp-GKR + LogUp*.
    fp_ops += estimate_online_iop_fp_ops(plan);

    // 3. Unified 4-tree BAT-sigma + Code-Switch PCS openings.
    fp_ops += estimate_code_switch_fp_ops(plan.tree0_layout, rp);
    fp_ops += estimate_code_switch_fp_ops(plan.tree1_layout, rp);
    fp_ops += estimate_code_switch_fp_ops(plan.tree2_layout, rp);
    fp_ops += estimate_code_switch_fp_ops(plan.tree3_layout, rp);

    return fp_ops;
}

double estimate_batch_zkp_fp_ops(const OnlinePoolPlan& plan,
                                 const JointMatrixLayout& bridge_layout,
                                 const JointMatrixLayout& stage_b_mask_layout,
                                 uint32_t batch_size,
                                 const RegimeParams& rp) noexcept {
    // Stage A (repeated B times): online Trees 1, 2, 3 + IOP + 4-tree online PCS (Trees 1, 2, 3, T_bridge).
    double stage_a_per_req = 0.0;
    stage_a_per_req += estimate_tree_ntt_fp_ops(plan.tree1_layout);
    stage_a_per_req += estimate_tree_ntt_fp_ops(plan.tree2_layout);
    stage_a_per_req += estimate_tree_ntt_fp_ops(plan.tree3_layout);
    stage_a_per_req += estimate_online_iop_fp_ops(plan);
    stage_a_per_req += estimate_code_switch_fp_ops(plan.tree1_layout, rp);
    stage_a_per_req += estimate_code_switch_fp_ops(plan.tree2_layout, rp);
    stage_a_per_req += estimate_code_switch_fp_ops(plan.tree3_layout, rp);
    stage_a_per_req += estimate_code_switch_fp_ops(bridge_layout, rp);

    // Stage B (once per batch): T_bridge + Stage-B mask tree + single shared PCS over (Tree 0, T_bridge, mask).
    double stage_b_ops = 0.0;
    stage_b_ops += estimate_tree_ntt_fp_ops(bridge_layout);
    stage_b_ops += estimate_tree_ntt_fp_ops(stage_b_mask_layout);
    stage_b_ops += estimate_code_switch_fp_ops(plan.tree0_layout, rp);
    stage_b_ops += estimate_code_switch_fp_ops(bridge_layout, rp);
    stage_b_ops += estimate_code_switch_fp_ops(stage_b_mask_layout, rp);

    return static_cast<double>(batch_size) * stage_a_per_req + stage_b_ops;
}

ProveMetrics compute_prove_metrics(const OnlinePoolPlan& plan,
                                   const RegimeParams& rp,
                                   const SessionDims& sdims,
                                   double prove_s,
                                   size_t proof_bytes,
                                   const HardwareSpec& hw) noexcept {
    ProveMetrics out;
    out.prove_s = prove_s;
    out.proof_mib = bytes_to_mib(proof_bytes);
    const double fp_ops = estimate_online_zkp_fp_ops(plan, rp);
    out.total_gfp_ops = fp_ops * 1e-9;
    if (prove_s > 0.0) {
        out.s_per_r_tok = prove_s / static_cast<double>(sdims.response_len);
        out.s_per_l_tok = prove_s / static_cast<double>(sdims.L_seq);
        out.achieved_gfp_ops_per_s = out.total_gfp_ops / prove_s;
        out.zkp_mfu_pct = 100.0 * out.achieved_gfp_ops_per_s / hw.peak_fp_gops;
    }
    return out;
}

// ============================================================================
// 3. Deterministic Fast Synthetic Model Builder (TINY / SMALL / 1B / 8B)
// ============================================================================

inline uint64_t splitmix64_step(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

inline void pack_int20_fast(int32_t w, uint8_t* dst) noexcept {
    const uint32_t u = static_cast<uint32_t>(w);
    dst[0] = static_cast<uint8_t>(u & 0xFFU);
    dst[1] = static_cast<uint8_t>((u >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((u >> 16U) & 0xFFU);
}

Seed256 make_det_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 73U + i * 31U + 19U) & 0xFFU);
    }
    return s;
}

TokenizerSpec make_synthetic_tokenizer(const TierConfig& tier) {
    uint32_t v_tok = 100U;
    if (tier.tier_id == "TINY") {
        v_tok = 100U;
    } else if (tier.tier_id == "SMALL") {
        v_tok = 512U;
    } else {
        v_tok = 151936U;  // Qwen3 production vocabulary
    }
    const auto dims = TokenizerDims::from_v_tok(v_tok, tier.D);
    TokenizerSpec tok;
    tok.V_tok = dims.V_tok;
    tok.D = dims.D;
    tok.B_tok = dims.B_tok;
    tok.B_V = dims.B_V;
    tok.V_pad = dims.V_pad;
    tok.valid_vocab.assign(tok.V_pad, 0U);
    tok.is_eos.assign(tok.V_pad, 0U);
    for (uint32_t i = 0; i < tok.V_tok; ++i) {
        tok.valid_vocab[i] = 1U;
    }
    // Place EOS at the very last valid token ID and zero its LM-head weights so
    // synthetic benchmarks always run the exact requested R decode steps.
    tok.is_eos[tok.V_tok - 1U] = 1U;
    tok.tokenizer_digest = compute_tokenizer_digest(tok);
    return tok;
}

struct SyntheticArchShape {
    uint32_t n_hidden = 2;
    uint32_t n_q = 2;
    uint32_t n_kv = 1;
    uint32_t n_ff = 2;
    uint32_t n_layers = 1;
};

SyntheticArchShape choose_synthetic_shape(const TierConfig& tier,
                                          const TokenizerSpec& tok,
                                          uint32_t target_active_mm) {
    SyntheticArchShape sh;
    if (tier.tier_id == "TINY") {
        sh = {2U, 2U, 1U, 2U, 1U};
    } else if (tier.tier_id == "SMALL") {
        sh = {4U, 4U, 2U, 8U, 4U};
    } else if (tier.tier_id == "0.5B") {
        // Qwen3-0.6B-like geometry: d_model=1024 (8*128), 16 Q, 8 KV, d_ff=3072 (24*128), 20 layers -> ~36k mm.
        sh = {8U, 16U, 8U, 24U, 20U};
    } else if (tier.tier_id == "1.5B") {
        // Qwen3-1.7B-like geometry: d_model=2048 (16*128), 16 Q, 8 KV, d_ff=6144 (48*128), 24 layers -> ~102k mm.
        sh = {16U, 16U, 8U, 48U, 24U};
    } else if (tier.tier_id == "3B") {
        // Qwen2.5-3B-like geometry: d_model=2048 (16*128), 16 Q, 2 KV, d_ff=11008 (86*128), 32 layers -> ~172k mm.
        sh = {16U, 16U, 2U, 86U, 32U};
    } else {
        // 8B geometry: d_model=4096 (32*128), 32 Q, 8 KV, d_ff=12288 (96*128), 28 layers -> ~390k mm.
        sh = {32U, 32U, 8U, 96U, 28U};
    }

    if (target_active_mm > 0U) {
        const uint32_t mm_per_layer =
            sh.n_hidden * sh.n_q + 2U * sh.n_hidden * sh.n_kv + sh.n_q * sh.n_hidden +
            2U * sh.n_hidden * sh.n_ff + sh.n_ff * sh.n_hidden;
        const uint32_t lm_mm = sh.n_hidden * tok.B_V;
        uint32_t desired_layers = 1U;
        if (target_active_mm > lm_mm && mm_per_layer > 0U) {
            desired_layers = (target_active_mm - lm_mm + mm_per_layer / 2U) / mm_per_layer;
            if (desired_layers == 0U) desired_layers = 1U;
        }
        // Clamp to all tier container capacities.
        const uint32_t drawers_per_layer =
            sh.n_hidden + sh.n_q + 2U * sh.n_kv + sh.n_q + sh.n_kv + sh.n_q +
            sh.n_hidden + sh.n_hidden + 3U * sh.n_ff + sh.n_hidden;
        const uint32_t avail_drawers =
            (tier.S_cap > tok.B_V + 1U + 2U * sh.n_hidden)
                ? (tier.S_cap - tok.B_V - 1U - 2U * sh.n_hidden)
                : 0U;
        const uint32_t lin_per_layer = sh.n_q + 2U * sh.n_kv + sh.n_hidden + 2U * sh.n_ff + sh.n_hidden;
        const uint32_t avail_lin = (tier.N_lin > tok.B_V) ? (tier.N_lin - tok.B_V) : 0U;
        const uint32_t avail_mm = (tier.I_mm > lm_mm) ? (tier.I_mm - lm_mm) : 0U;
        const uint32_t emb_w = sh.n_hidden * tok.B_tok;
        const uint32_t avail_w =
            (tier.R_cap > 1U + emb_w + lm_mm) ? (tier.R_cap - 1U - emb_w - lm_mm) : 0U;

        uint32_t max_layers = desired_layers;
        max_layers = std::min(max_layers, avail_drawers / std::max(1U, drawers_per_layer));
        max_layers = std::min(max_layers, avail_lin / std::max(1U, lin_per_layer));
        max_layers = std::min(max_layers, avail_mm / std::max(1U, mm_per_layer));
        max_layers = std::min(max_layers, avail_w / std::max(1U, mm_per_layer));
        max_layers = std::min(max_layers, (tier.B_norm - sh.n_hidden) / std::max(1U, 2U * sh.n_hidden));
        max_layers = std::min(max_layers, (tier.G_norm - 2U) / 2U);
        max_layers = std::min(max_layers, tier.B_rope / std::max(1U, sh.n_q + sh.n_kv));
        max_layers = std::min(max_layers, tier.B_swiglu / std::max(1U, sh.n_ff));
        max_layers = std::min(max_layers, tier.B_attn / std::max(1U, sh.n_q));
        sh.n_layers = std::max(1U, max_layers);
    }
    return sh;
}

StaticModelBundle build_synthetic_model(const TierConfig& tier,
                                        const TokenizerSpec& tok,
                                        uint32_t target_active_mm,
                                        uint64_t seed) {
    const uint32_t D = tier.D;
    const auto& luts = PublicLuts::instance();
    const auto sh = choose_synthetic_shape(tier, tok, target_active_mm);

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

    std::vector<uint32_t> blocks_to_fill;
    blocks_to_fill.reserve(tier.R_cap / 2U);

    auto alloc_drawer = [&]() -> uint32_t {
        const uint32_t d = next_drawer++;
        ARCHZKP_CHECK(d < tier.S_cap - tok.B_V);
        m.active_drawer[d] = 1U;
        return d;
    };

    auto add_emb = [&](uint32_t count) -> std::vector<uint32_t> {
        std::vector<uint32_t> ds;
        ds.reserve(count);
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t u = next_emb++;
            const uint32_t d = alloc_drawer();
            const uint32_t base_w = next_w;
            next_w += tok.B_tok;
            ARCHZKP_CHECK(next_w <= tier.R_cap);
            // Populate first 16 vocab blocks (covers prompt & generated tokens quickly).
            const uint32_t fill_cnt = std::min<uint32_t>(tok.B_tok, 16U);
            for (uint32_t b = 0; b < fill_cnt; ++b) {
                blocks_to_fill.push_back(base_w + b);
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
        ARCHZKP_CHECK(g < tier.G_norm);
        std::vector<uint32_t> dsts;
        dsts.reserve(srcs.size());
        for (size_t k = 0; k < srcs.size(); ++k) {
            dsts.push_back(alloc_drawer());
        }
        m.b_grp[g] = 1U;
        m.pivot_norm[g] = dsts.front();
        m.count_norm[g] = static_cast<uint32_t>(srcs.size());
        m.eff_dim[g] = static_cast<uint32_t>(srcs.size()) * D;
        m.m_dim[g] = m.eff_dim[g];
        m.eps_scaled[g] = 168ULL;
        m.num_scale[g] = luts.lookup_norm_scale(m.eff_dim[g]);
        for (size_t k = 0; k < srcs.size(); ++k) {
            const uint32_t u = next_norm++;
            ARCHZKP_CHECK(u < tier.B_norm);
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
                          const std::vector<uint32_t>& res_srcs,
                          const std::vector<uint32_t>& dst_override,
                          bool is_lm_head = false) -> std::vector<uint32_t> {
        std::vector<uint32_t> dsts;
        dsts.reserve(out_tiles);
        const uint32_t eos_tile = (tok.V_tok - 1U) / D;
        for (uint32_t o = 0; o < out_tiles; ++o) {
            const uint32_t u = next_lin++;
            ARCHZKP_CHECK(u < tier.N_lin);
            const uint32_t d = dst_override.empty() ? alloc_drawer() : dst_override[o];
            m.active_drawer[d] = 1U;
            m.is_real_lin[u] = 1U;
            m.dst_lin[u] = d;
            m.fanin_lin[u] = static_cast<uint32_t>(srcs.size());
            if (!res_srcs.empty()) {
                m.res_en[u] = 1U;
                m.src_res[u] = res_srcs[o];
            }
            if (is_lm_head && o == eos_tile) {
                // Strong negative bias on EOS token so synthetic runs never terminate early.
                const uint32_t eos_col = (tok.V_tok - 1U) % D;
                m.beta[static_cast<size_t>(u) * D + eos_col] = -1000000;
            }
            for (uint32_t s : srcs) {
                const uint32_t i = next_mm++;
                const uint32_t w = next_w++;
                ARCHZKP_CHECK(i < tier.I_mm);
                ARCHZKP_CHECK(w < tier.R_cap);
                if (!is_lm_head || o < 16U) {
                    blocks_to_fill.push_back(w);
                }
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
        ARCHZKP_CHECK(u < tier.B_rope);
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

    auto cur = add_emb(sh.n_hidden);
    for (uint32_t layer = 0; layer < sh.n_layers; ++layer) {
        auto normed = add_rmsnorm(cur);
        auto q_raw = add_linear(normed, sh.n_q, {}, {});
        auto k_raw = add_linear(normed, sh.n_kv, {}, {});
        auto v_raw = add_linear(normed, sh.n_kv, {}, {});

        std::vector<uint32_t> q_rot;
        q_rot.reserve(sh.n_q);
        for (uint32_t h = 0; h < sh.n_q; ++h) {
            q_rot.push_back(add_rope(q_raw[h]));
        }
        std::vector<uint32_t> k_rot;
        k_rot.reserve(sh.n_kv);
        for (uint32_t h = 0; h < sh.n_kv; ++h) {
            k_rot.push_back(add_rope(k_raw[h]));
        }

        std::vector<uint32_t> attn_out;
        attn_out.reserve(sh.n_q);
        for (uint32_t h = 0; h < sh.n_q; ++h) {
            const uint32_t slot = next_attn++;
            ARCHZKP_CHECK(slot < tier.B_attn);
            const uint32_t dst = alloc_drawer();
            const uint32_t kv_h = h % sh.n_kv;
            m.is_real_attn[slot] = 1U;
            m.src_Q[slot] = q_rot[h];
            m.src_K[slot] = k_rot[kv_h];
            m.src_V[slot] = v_raw[kv_h];
            m.dst_O[slot] = dst;
            m.q_scale[slot] = 1024U;
            m.W_swa[slot] = tier.T_max;
            attn_out.push_back(dst);
        }

        cur = add_linear(attn_out, sh.n_hidden, cur, {});
        auto mlp_in = add_rmsnorm(cur);
        auto gate = add_linear(mlp_in, sh.n_ff, {}, {});
        auto up = add_linear(mlp_in, sh.n_ff, {}, {});
        std::vector<uint32_t> swi_out;
        swi_out.reserve(sh.n_ff);
        for (uint32_t f = 0; f < sh.n_ff; ++f) {
            const uint32_t u = next_swi++;
            ARCHZKP_CHECK(u < tier.B_swiglu);
            const uint32_t dst = alloc_drawer();
            m.is_real_swiglu[u] = 1U;
            m.src_gate[u] = gate[f];
            m.src_up[u] = up[f];
            m.dst_swiglu[u] = dst;
            swi_out.push_back(dst);
        }
        cur = add_linear(swi_out, sh.n_hidden, cur, {});
    }

    auto final_norm = add_rmsnorm(cur);
    std::vector<uint32_t> logit_drawers;
    logit_drawers.reserve(tok.B_V);
    for (uint32_t b = 0; b < tok.B_V; ++b) {
        logit_drawers.push_back(tier.S_cap - tok.B_V + b);
    }
    (void)add_linear(final_norm, tok.B_V, {}, logit_drawers, /*is_lm_head=*/true);

    // Parallel deterministic weight tile fill (keeps 1B/8B synthetic setup < 0.2s).
    const size_t tile_elems = static_cast<size_t>(D) * static_cast<size_t>(D);
    const size_t num_fill = blocks_to_fill.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (ptrdiff_t idx = 0; idx < static_cast<ptrdiff_t>(num_fill); ++idx) {
        const uint32_t wid = blocks_to_fill[static_cast<size_t>(idx)];
        uint64_t st = seed ^ (static_cast<uint64_t>(wid) * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL);
        uint8_t* dst = m.W_packed.data() + static_cast<size_t>(wid) * tile_elems * 3ULL;
        for (size_t e = 0; e < tile_elems; ++e) {
            const int32_t w = static_cast<int32_t>(splitmix64_step(st) % 513ULL) - 256;
            pack_int20_fast(w, dst + e * 3ULL);
        }
    }

    m.validate_metadata(tok);
    return m;
}

// ============================================================================
// 4. Replica Fixture & Verification Timing Helpers
// ============================================================================

struct DirectReplicaFixture {
    PublicStaticCommitment replica_cm;
    JointMasterTree static_tree;
    Digest256 replica_digest{};
    double static_commit_s = 0.0;
};

DirectReplicaFixture mint_direct_replica(const StaticModelBundle& model,
                                         const TokenizerSpec& tok,
                                         const std::string& vault_dir,
                                         uint64_t max_queries,
                                         const RegimeParams& regime,
                                         const Seed256& prf_seed,
                                         const Digest256& dummy_master_digest,
                                         bool prefer_cuda) {
    const uint64_t max_openings = max_queries + 1ULL;
    const auto t0 = std::chrono::steady_clock::now();
    auto st = commit_static_master_tree(model, prf_seed, max_openings, regime, prefer_cuda);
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

double verify_inference_with_threads_ms(int num_threads,
                                        const Digest256& rep_dig,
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
    omp_set_num_threads(std::max(1, num_threads));
#else
    (void)num_threads;
#endif
    const auto v0 = std::chrono::steady_clock::now();
    verify_inference(rep_dig, replica_cm, tok, prompt, resp, max_new, nonce, proof, regime);
    const auto v1 = std::chrono::steady_clock::now();
#if defined(_OPENMP)
    omp_set_num_threads(prev_threads);
#endif
    return std::chrono::duration<double, std::milli>(v1 - v0).count();
}

double verify_inference_batch_with_threads_ms(int num_threads,
                                              const Digest256& rep_dig,
                                              const PublicStaticCommitment& replica_cm,
                                              const TokenizerSpec& tok,
                                              std::span<const BatchRequestSpec> requests,
                                              const BatchInferenceProof& proof,
                                              const RegimeParams& regime) {
#if defined(_OPENMP)
    const int prev_threads = omp_get_max_threads();
    omp_set_num_threads(std::max(1, num_threads));
#else
    (void)num_threads;
#endif
    const auto v0 = std::chrono::steady_clock::now();
    verify_inference_batch(rep_dig, replica_cm, tok, requests, proof, regime);
    const auto v1 = std::chrono::steady_clock::now();
#if defined(_OPENMP)
    omp_set_num_threads(prev_threads);
#endif
    return std::chrono::duration<double, std::milli>(v1 - v0).count();
}

struct GpuArenaScope {
    bool prev = is_prover_gpu_arena_enabled();

    explicit GpuArenaScope(bool requested) noexcept {
        set_prover_gpu_arena_enabled(requested);
    }

    ~GpuArenaScope() {
        release_prover_gpu_arena();
        set_prover_gpu_arena_enabled(prev);
    }
};

Digest256 derive_batch_nonce(const Digest256& base_nonce, uint32_t idx) {
    Blake3State st;
    st.init();
    constexpr char kTag[] = "AZKP_BENCH_BATCH_NONCE_V3";
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1U));
    st.update(base_nonce);
    st.update_u32_le(idx);
    return st.finalize_256();
}

// ============================================================================
// 5. CLI Parsing & Case Specification
// ============================================================================

struct BenchCase {
    uint32_t prompt_len = 16;
    uint32_t resp_len = 48;
};

uint32_t parse_u32_strict(const std::string& s, const char* flag) {
    if (s.empty()) {
        throw std::invalid_argument(std::string("Empty integer for ") + flag);
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument(std::string("Invalid integer for ") + flag + ": " + s);
        }
    }
    const unsigned long long v = std::stoull(s);
    if (v > 0xFFFFFFFFULL) {
        throw std::invalid_argument(std::string("Integer overflow for ") + flag + ": " + s);
    }
    return static_cast<uint32_t>(v);
}

std::optional<bool> parse_env_bool(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return std::nullopt;
    }
    const std::string val(raw);
    if (val == "1" || val == "true" || val == "TRUE" || val == "yes" || val == "on") {
        return true;
    }
    if (val == "0" || val == "false" || val == "FALSE" || val == "no" || val == "off") {
        return false;
    }
    throw std::invalid_argument(std::string("Invalid boolean env ") + name + ": " + val);
}

std::optional<uint32_t> parse_env_u32(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return std::nullopt;
    }
    return parse_u32_strict(std::string(raw), name);
}

std::vector<BenchCase> parse_cases_list(const std::string& spec) {
    if (spec.empty()) {
        throw std::invalid_argument("--cases must not be empty");
    }
    std::vector<BenchCase> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= item.size()) {
            throw std::invalid_argument("Invalid --cases entry (expected P:R): " + item);
        }
        BenchCase bc;
        bc.prompt_len = parse_u32_strict(item.substr(0, colon), "--cases P");
        bc.resp_len = parse_u32_strict(item.substr(colon + 1), "--cases R");
        if (bc.prompt_len == 0U || bc.resp_len == 0U) {
            throw std::invalid_argument("--cases P and R must be >= 1: " + item);
        }
        out.push_back(bc);
    }
    if (out.empty()) {
        throw std::invalid_argument("No cases parsed from --cases");
    }
    return out;
}

std::vector<uint32_t> make_valid_prompt(const TokenizerSpec& tok, uint32_t prompt_len) {
    std::vector<uint32_t> prompt;
    prompt.reserve(prompt_len);
    uint32_t cursor = 1U;
    while (prompt.size() < prompt_len) {
        if (cursor >= tok.V_tok) {
            cursor = 0U;
        }
        if (tok.valid_vocab[cursor] == 1U && tok.is_eos[cursor] == 0U) {
            prompt.push_back(cursor);
        }
        ++cursor;
    }
    return prompt;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage:\n"
        << "  " << prog << "                          # Fast <2s CTest smoke mode (TINY --fast-test)\n"
        << "  " << prog << " --bench --tier <TINY|SMALL|0.5B|1.5B|3B|8B>\n"
        << "      [--model <path.azkp_model> --tokenizer <path.azkp_tok>]\n"
        << "      [--cases <P1:R1,P2:R2,...>] [--seq-len <T>] [--batch <B>]\n"
        << "      [--regime ca|d3|johnson] [--pow-bits 28] [--active-mm <N>]\n"
        << "      [--gpu-arena|--no-gpu-arena] [--gen-witness-only] [--fast-test] [--cpu-only]\n"
        << "  Env overrides: ARCHZKP_BENCH_GPU_ARENA=1, ARCHZKP_BENCH_BATCH=<B>, ARCHZKP_BENCH_T=<T>\n";
}

// ============================================================================
// 6. Fast CTest Smoke Mode (< 2s on TINY)
// ============================================================================

void run_fast_smoke_test(const HardwareSpec& hw, const fs::path& tmp_root) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto tier = TierConfig::get("TINY");
    const auto tok = make_synthetic_tokenizer(tier);
    const auto model = build_synthetic_model(tier, tok, 0U, 20261214ULL);
    const auto cnt = count_model_active(model);
    ARCHZKP_CHECK(cnt.active_mm > 0ULL);
    ARCHZKP_CHECK(cnt.active_attn > 0ULL);

    const auto regime = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<uint32_t> prompt = make_valid_prompt(tok, 1U);
    const uint32_t max_new = 2U;

    const bool use_cuda = cuda_vm_available();
    GenerationResult gen;
    BatchWitnessBus bus;
    double bw_ms = 0.0;
    if (use_cuda) {
        CudaVmEngine eng(model, tok, 32U);
        gen = eng.generate_greedy(prompt, max_new, CudaLinearKernelMode::PTX_IMMA_3X3);
        const auto w0 = std::chrono::steady_clock::now();
        bus = eng.run_batch_witness(prompt, gen.response_tokens, max_new,
                                    CudaLinearKernelMode::PTX_IMMA_3X3, true);
        const auto w1 = std::chrono::steady_clock::now();
        bw_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    } else {
        gen = generate_greedy_cpu(model, tok, prompt, max_new);
        const auto w0 = std::chrono::steady_clock::now();
        bus = run_batch_witness_cpu(model, tok, prompt, gen.response_tokens, max_new, true);
        const auto w1 = std::chrono::steady_clock::now();
        bw_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    }
    ARCHZKP_CHECK(gen.response_tokens.size() == max_new);

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(gen.response_tokens.size()), tier.T_max);

    const fs::path vault_dir = tmp_root / "smoke_rvault";
    auto fix = mint_direct_replica(model, tok, vault_dir.string(), 8ULL, regime,
                                   make_det_seed(1), make_det_seed(2), use_cuda);
    const auto nonce = make_det_seed(3);
    const auto inf = prove_inference(model, tok, fix.replica_cm, vault_dir.string(),
                                     prompt, gen.response_tokens, max_new, nonce, regime,
                                     make_det_seed(4), make_det_seed(5), use_cuda,
                                     &fix.static_tree, &bus);

    const double v1_ms = verify_inference_with_threads_ms(
        1, fix.replica_digest, fix.replica_cm, tok, prompt, gen.response_tokens, max_new,
        nonce, inf.proof, regime);
    const double v32_ms = verify_inference_with_threads_ms(
        32, fix.replica_digest, fix.replica_cm, tok, prompt, gen.response_tokens, max_new,
        nonce, inf.proof, regime);

    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, fix.replica_cm.max_openings, regime);
    ARCHZKP_CHECK(plan.tree1_layout.rate_inv == regime.online_rs_rate_inv);
    ARCHZKP_CHECK(regime.q_pcs_for_rate(plan.tree1_layout.rate_inv) == regime.online_q_pcs);
    ARCHZKP_CHECK(plan.tree0_layout.rate_inv == regime.rs_rate_inv);
    ARCHZKP_CHECK(regime.q_pcs_for_rate(plan.tree0_layout.rate_inv) == regime.q_pcs);
    const auto pm = compute_prefill_metrics(tier, cnt, static_cast<uint32_t>(prompt.size()), gen.prefill_ms, hw);
    const auto dm = compute_decode_metrics(tier, cnt, static_cast<uint32_t>(prompt.size()),
                                           static_cast<uint32_t>(gen.response_tokens.size()), gen.decode_ms, hw);
    const auto bwm = compute_batch_witness_metrics(tier, cnt, sdims, bw_ms, hw);
    const auto prm = compute_prove_metrics(plan, regime, sdims, inf.prove_ms * 1e-3, inf.proof_bytes, hw);

    ARCHZKP_CHECK(std::isfinite(pm.model_mfu_pct) && pm.model_mfu_pct >= 0.0);
    ARCHZKP_CHECK(std::isfinite(pm.imma_hfu_pct) && pm.imma_hfu_pct >= 0.0);
    ARCHZKP_CHECK(std::isfinite(dm.mbu_pct) && dm.mbu_pct >= 0.0);
    ARCHZKP_CHECK(std::isfinite(bwm.container_imma_hfu_pct) && bwm.container_imma_hfu_pct >= 0.0);
    ARCHZKP_CHECK(std::isfinite(prm.zkp_mfu_pct) && prm.zkp_mfu_pct > 0.0);
    ARCHZKP_CHECK(v1_ms > 0.0 && v32_ms > 0.0);

    const auto t1 = std::chrono::steady_clock::now();
    const double total_s = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::fixed << std::setprecision(3)
              << "[PASS] test_bench_mfu smoke (TINY, fast-test, gpu=\"" << hw.gpu_name
              << "\", hbm=" << std::setprecision(0) << hw.peak_hbm_gbs << " GB/s): "
              << std::setprecision(3)
              << "prefill=" << pm.ms << "ms, decode=" << dm.ms << "ms, bw=" << bwm.ms
              << "ms, tree0=" << fix.static_commit_s << "s, prove=" << prm.prove_s
              << "s (ZKP-MFU=" << prm.zkp_mfu_pct << "%), verify_1T=" << v1_ms
              << "ms, verify_32T=" << v32_ms << "ms, total=" << total_s << "s\n";
}

// ============================================================================
// 7. Full Sub-Stage Benchmark Mode (--bench)
// ============================================================================

struct BenchConfig {
    std::string tier_id = "SMALL";
    std::string model_path;
    std::string tok_path;
    std::vector<BenchCase> cases;
    std::string regime_str = "ca";
    uint32_t pow_bits = 28U;
    uint32_t active_mm_target = 0U;
    uint32_t batch_size = 1U;
    uint32_t seq_len_override = 0U;
    bool gen_witness_only = false;
    bool fast_test = false;
    bool prefer_cuda = true;
    std::optional<bool> gpu_arena;
};

void run_full_benchmark(const BenchConfig& cfg, const HardwareSpec& hw, const fs::path& tmp_root) {
    const bool requested_arena = cfg.gpu_arena.value_or(is_prover_gpu_arena_enabled());
    const GpuArenaScope arena_scope(requested_arena);

    double peak_vram_gib = query_used_vram_gib();
    auto sample_vram = [&]() {
        const double cur = query_used_vram_gib();
        if (cur > peak_vram_gib) peak_vram_gib = cur;
    };

    TokenizerSpec tok;
    StaticModelBundle model;
    std::string model_desc;
    if (!cfg.model_path.empty()) {
        ARCHZKP_CHECK(!cfg.tok_path.empty());
        tok = TokenizerSpec::load_from_file(cfg.tok_path);
        model = StaticModelBundle::load_from_file(cfg.model_path);
        model_desc = cfg.model_path;
    } else {
        const auto tier = TierConfig::get(cfg.tier_id);
        tok = make_synthetic_tokenizer(tier);
        model = build_synthetic_model(tier, tok, cfg.active_mm_target, 20261214ULL);
        model_desc = "synthetic-" + tier.tier_id;
    }
    sample_vram();

    const auto& tier = model.tier;
    const auto cnt = count_model_active(model);
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const SecurityRegime reg_enum = parse_regime(cfg.regime_str);
    const RegimeParams regime = cfg.fast_test
                                    ? RegimeParams::make_fast_test(reg_enum)
                                    : RegimeParams::make_production(reg_enum, cfg.pow_bits);
    const bool use_cuda = cfg.prefer_cuda && cuda_vm_available();

    uint32_t max_total_tokens = 2U;
    for (const auto& bc : cfg.cases) {
        const uint64_t tot64 = static_cast<uint64_t>(bc.prompt_len) + static_cast<uint64_t>(bc.resp_len);
        if (tot64 > static_cast<uint64_t>(tier.T_max)) {
            throw std::invalid_argument(
                "Benchmark case P+R=" + std::to_string(tot64) + " exceeds tier " +
                tier.tier_id + " T_max=" + std::to_string(tier.T_max));
        }
        const uint32_t tot = static_cast<uint32_t>(tot64);
        if (tot > max_total_tokens) max_total_tokens = tot;
    }
    // Engine max_seq_len must accommodate next_pow2(L_seq) for BatchWitness!
    const uint32_t engine_max_seq = static_cast<uint32_t>(
        std::min<uint64_t>(tier.T_max, next_pow2_u64(static_cast<uint64_t>(max_total_tokens))));

    std::cout << "================================================================================\n";
    std::cout << "ArchZKP Hopper GPU Sub-Stage Profiler & MFU/HFU Benchmark\n";
    std::cout << "================================================================================\n";
    std::cout << std::fixed << std::setprecision(2)
              << "  GPU           : " << hw.gpu_name
              << (use_cuda ? " [CUDA ACTIVE]" : " [CPU FALLBACK]")
              << (is_prover_gpu_arena_enabled() ? " [GPU ARENA ON]" : "") << "\n"
              << "  HW Peaks      : INT8=" << hw.peak_int8_tops << " TOPS | BF16="
              << hw.peak_bf16_tflops << " TFLOPS | HBM=" << hw.peak_hbm_gbs
              << " GB/s | Fp=" << hw.peak_fp_gops << " G-Fp-Op/s\n"
              << "  Model         : " << model_desc << " (tier=" << tier.tier_id
              << ", D=" << tier.D << ", S_cap=" << tier.S_cap << ", I_mm=" << tier.I_mm
              << ", V_tok=" << tok.V_tok << ", B_V=" << tok.B_V << ")\n"
              << "  Occupancy     : active_mm=" << cnt.active_mm << "/" << tier.I_mm
              << " (" << (100.0 * static_cast<double>(cnt.active_mm) / static_cast<double>(tier.I_mm))
              << "%), active_lin=" << cnt.active_lin << ", active_attn=" << cnt.active_attn
              << ", active_drawers=" << cnt.active_drawers << "/" << tier.S_cap << "\n"
              << "  Regime        : " << regime_to_string(regime.regime)
              << " (pow_bits=" << regime.pow_bits
              << ", static_rate=1/" << regime.rs_rate_inv << " q_pcs=" << regime.q_pcs
              << ", online_rate=1/" << regime.online_rs_rate_inv << " online_q_pcs=" << regime.online_q_pcs
              << ", ood=" << regime.num_ood_samples
              << ", batch=" << cfg.batch_size
              << ", fast_test=" << (cfg.fast_test ? "true" : "false")
              << ", gen_witness_only=" << (cfg.gen_witness_only ? "true" : "false") << ")\n";
    if (hw.has_cuda) {
        std::cout << "  GPU VRAM Tot  : " << query_total_vram_gib() << " GiB\n";
    }
    std::cout << "================================================================================\n";

    // Run VM generation & batch-witness timing inside a dedicated scope and destroy CudaVmEngine
    // BEFORE committing Tree 0 and running prove_inference / prove_inference_batch so engine VRAM
    // never overlaps with Tree 0 or ZKP proving on 8B / long-T runs!
    struct CaseVmTiming {
        std::vector<uint32_t> prompt;
        GenerationResult gen;
        double bw_ms = 0.0;
    };
    std::vector<CaseVmTiming> vm_timings;
    vm_timings.reserve(cfg.cases.size());
    BatchWitnessBus single_case_bus;
    bool have_single_case_bus = false;
    {
        std::unique_ptr<CudaVmEngine> cuda_eng;
        if (use_cuda) {
            cuda_eng = std::make_unique<CudaVmEngine>(model, tok, engine_max_seq);
            sample_vram();
        }
        const bool retain_single_bus =
            (!cfg.gen_witness_only && cfg.batch_size <= 1U && cfg.cases.size() == 1U);

        for (size_t ci = 0; ci < cfg.cases.size(); ++ci) {
            const auto& bc = cfg.cases[ci];
            CaseVmTiming item;
            item.prompt = make_valid_prompt(tok, bc.prompt_len);
            const uint32_t max_new = bc.resp_len;

            // Warmup a tiny 1-token pass on first case to eliminate CUDA JIT/context first-call skew.
            if (ci == 0 && use_cuda && cuda_eng) {
                const auto warm_prompt = make_valid_prompt(tok, 1U);
                (void)cuda_eng->generate_greedy(warm_prompt, 1U, CudaLinearKernelMode::PTX_IMMA_3X3);
            }

            BatchWitnessBus bus;
            if (use_cuda && cuda_eng) {
                item.gen = cuda_eng->generate_greedy(item.prompt, max_new, CudaLinearKernelMode::PTX_IMMA_3X3);
                sample_vram();
                const auto w0 = std::chrono::steady_clock::now();
                bus = cuda_eng->run_batch_witness(item.prompt, item.gen.response_tokens, max_new,
                                                  CudaLinearKernelMode::PTX_IMMA_3X3, true,
                                                  /*minimal_online_bus=*/retain_single_bus);
                const auto w1 = std::chrono::steady_clock::now();
                item.bw_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
                sample_vram();
            } else {
                item.gen = generate_greedy_cpu(model, tok, item.prompt, max_new);
                const auto w0 = std::chrono::steady_clock::now();
                bus = run_batch_witness_cpu(model, tok, item.prompt, item.gen.response_tokens, max_new, true);
                const auto w1 = std::chrono::steady_clock::now();
                item.bw_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
            }
            if (retain_single_bus) {
                single_case_bus = std::move(bus);
                have_single_case_bus = true;
            }
            vm_timings.push_back(std::move(item));
        }
        cuda_eng.reset();
    }

    // Commit Tree 0 once (if proving is enabled) with zero resident CudaVmEngine VRAM!
    std::unique_ptr<DirectReplicaFixture> replica_fix;
    std::string rvault_dir;
    if (!cfg.gen_witness_only) {
        const fs::path vpath = tmp_root / ("bench_rvault_" + tier.tier_id);
        rvault_dir = vpath.string();
        const uint64_t q_rep = std::max<uint64_t>(tier.Q_rep_default, cfg.cases.size() + 4ULL);
        replica_fix = std::make_unique<DirectReplicaFixture>(mint_direct_replica(
            model, tok, rvault_dir, q_rep, regime, make_det_seed(21), make_det_seed(22), use_cuda));
        sample_vram();
        std::cout << std::fixed << std::setprecision(3)
                  << "\n[Tree 0 Commit] " << replica_fix->static_commit_s << " s"
                  << " | VRAM=" << std::setprecision(2) << query_used_vram_gib()
                  << " GiB | Host VmHWM=" << query_host_vmhwm_gib() << " GiB\n";
    }

    for (size_t ci = 0; ci < cfg.cases.size(); ++ci) {
        const auto& bc = cfg.cases[ci];
        const auto& prompt = vm_timings[ci].prompt;
        const auto& gen = vm_timings[ci].gen;
        const double bw_ms = vm_timings[ci].bw_ms;
        const uint32_t max_new = bc.resp_len;

        const uint32_t resp_len = static_cast<uint32_t>(gen.response_tokens.size());
        const auto sdims = SessionDims::compute(bc.prompt_len, resp_len, tier.T_max);
        const auto pm = compute_prefill_metrics(tier, cnt, bc.prompt_len, gen.prefill_ms, hw);
        const auto dm = compute_decode_metrics(tier, cnt, bc.prompt_len, resp_len, gen.decode_ms, hw);
        const auto bwm = compute_batch_witness_metrics(tier, cnt, sdims, bw_ms, hw);

        std::cout << "\n--------------------------------------------------------------------------------\n";
        std::cout << "Case " << (ci + 1) << "/" << cfg.cases.size()
                  << ": P=" << bc.prompt_len << ", R=" << resp_len
                  << " (L_seq=" << sdims.L_seq << ", T=" << sdims.T << ", K_pad=" << sdims.K_pad
                  << ", batch=" << cfg.batch_size << ")\n";
        std::cout << std::fixed
                  << "  Prefill         : " << std::setprecision(3) << pm.ms << " ms"
                  << " | " << std::setprecision(1) << pm.tok_per_s << " tok/s"
                  << " | Model-MFU=" << std::setprecision(3) << pm.model_mfu_pct << "%"
                  << " | IMMA-HFU=" << pm.imma_hfu_pct << "%\n"
                  << "  Decode          : " << std::setprecision(3) << dm.ms << " ms"
                  << " | " << std::setprecision(1) << dm.tok_per_s << " tok/s"
                  << " | Model-MFU=" << std::setprecision(3) << dm.model_mfu_pct << "%"
                  << " | IMMA-HFU=" << dm.imma_hfu_pct << "%"
                  << " | MBU=" << dm.mbu_pct << "%\n"
                  << "  BatchWitness    : " << std::setprecision(3) << bwm.ms << " ms"
                  << " | Container-IMMA-HFU=" << bwm.container_imma_hfu_pct << "%"
                  << " | Model-MFU=" << bwm.model_mfu_pct << "%\n";

        if (!cfg.gen_witness_only && replica_fix) {
            const auto plan = OnlinePoolPlan::build(
                tier, tok_dims, sdims, replica_fix->replica_cm.max_openings, regime);
            const auto& t1_lay = plan.tree1_layout;
            const auto& t0_lay = plan.tree0_layout;
            std::cout << "  RS Layouts      : Tree1(k_msg=" << t1_lay.k_msg
                      << ", rate_inv=" << t1_lay.rate_inv
                      << ", n_code=" << t1_lay.n_code
                      << ", q_pcs=" << regime.q_pcs_for_rate(t1_lay.rate_inv) << ")"
                      << " | Tree0(k_msg=" << t0_lay.k_msg
                      << ", rate_inv=" << t0_lay.rate_inv
                      << ", n_code=" << t0_lay.n_code
                      << ", q_pcs=" << regime.q_pcs_for_rate(t0_lay.rate_inv) << ")\n";

            if (cfg.batch_size <= 1U) {
                const auto nonce = make_det_seed(static_cast<uint8_t>(40U + ci));
                BatchWitnessBus* pre_bus = have_single_case_bus ? &single_case_bus : nullptr;
                const auto inf = prove_inference(
                    model, tok, replica_fix->replica_cm, rvault_dir,
                    prompt, gen.response_tokens, max_new, nonce, regime,
                    make_det_seed(static_cast<uint8_t>(60U + ci)),
                    make_det_seed(static_cast<uint8_t>(80U + ci)),
                    use_cuda, &replica_fix->static_tree, pre_bus, pre_bus);
                have_single_case_bus = false;
                sample_vram();

                const auto prm = compute_prove_metrics(
                    plan, regime, sdims, inf.prove_ms * 1e-3, inf.proof_bytes, hw);

                const double v1_ms = verify_inference_with_threads_ms(
                    1, replica_fix->replica_digest, replica_fix->replica_cm, tok,
                    prompt, gen.response_tokens, max_new, nonce, inf.proof, regime);
                const double v32_ms = verify_inference_with_threads_ms(
                    32, replica_fix->replica_digest, replica_fix->replica_cm, tok,
                    prompt, gen.response_tokens, max_new, nonce, inf.proof, regime);

                std::cout << std::fixed
                          << "  Tree 0 Commit   : " << std::setprecision(3) << replica_fix->static_commit_s << " s (amortized)\n"
                          << "  ProveInference  : " << std::setprecision(3) << prm.prove_s << " s"
                          << " | " << prm.s_per_r_tok << " s/R_tok"
                          << " | " << prm.s_per_l_tok << " s/L_tok"
                          << " | proof=" << prm.proof_mib << " MiB"
                          << " | ZKP-MFU=" << prm.zkp_mfu_pct << "%"
                          << " (" << std::setprecision(2) << prm.achieved_gfp_ops_per_s
                          << " G-Fp-Op/s, est " << prm.total_gfp_ops << " G-Fp-Op)\n"
                          << "  VerifyInference : 1T=" << std::setprecision(2) << v1_ms << " ms"
                          << " | 32T=" << v32_ms << " ms\n";
            } else {
                const Digest256 base_nonce = make_det_seed(static_cast<uint8_t>(40U + ci));
                std::vector<BatchRequestSpec> batch_reqs;
                batch_reqs.reserve(cfg.batch_size);
                for (uint32_t b = 0; b < cfg.batch_size; ++b) {
                    BatchRequestSpec req;
                    req.prompt = prompt;
                    req.response = gen.response_tokens;
                    req.max_new_tokens = max_new;
                    req.client_nonce = derive_batch_nonce(base_nonce, b);
                    batch_reqs.push_back(std::move(req));
                }

                // Let prove_inference_batch stream witnesses sequentially with short-lived VM scope
                // (reclaiming GPU arenas if VRAM is tight and destroying CudaVmEngine before Stage A).
                const auto binf = prove_inference_batch(
                    model, tok, replica_fix->replica_cm, rvault_dir,
                    batch_reqs, regime,
                    make_det_seed(static_cast<uint8_t>(60U + ci)),
                    make_det_seed(static_cast<uint8_t>(80U + ci)),
                    use_cuda, &replica_fix->static_tree);
                sample_vram();

                const double v1_ms = verify_inference_batch_with_threads_ms(
                    1, replica_fix->replica_digest, replica_fix->replica_cm, tok,
                    batch_reqs, binf.proof, regime);
                const double v32_ms = verify_inference_batch_with_threads_ms(
                    32, replica_fix->replica_digest, replica_fix->replica_cm, tok,
                    batch_reqs, binf.proof, regime);

                const uint64_t total_T =
                    static_cast<uint64_t>(cfg.batch_size) * static_cast<uint64_t>(sdims.T);
                const double prove_s = binf.prove_ms * 1e-3;
                const double tok_per_s = (prove_s > 0.0) ? (static_cast<double>(total_T) / prove_s) : 0.0;
                const double proof_mib = bytes_to_mib(binf.proof_bytes);
                const double mib_per_req = proof_mib / static_cast<double>(cfg.batch_size);
                const double peak_ram_gib = query_host_vmhwm_gib();

                const auto bridge_layout = build_batch_bridge_layout(cfg.batch_size, regime);
                const auto stage_b_mask_layout = build_batch_stage_b_mask_layout(regime);
                const double batch_gfp_ops =
                    estimate_batch_zkp_fp_ops(plan, bridge_layout, stage_b_mask_layout, cfg.batch_size, regime) * 1e-9;
                const double achieved_gfp_s = (prove_s > 0.0) ? (batch_gfp_ops / prove_s) : 0.0;
                const double zkp_mfu_pct = 100.0 * achieved_gfp_s / hw.peak_fp_gops;

                std::cout << std::fixed
                          << "  Tree 0 Commit   : " << std::setprecision(3) << replica_fix->static_commit_s << " s (amortized)\n"
                          << "  ProveBatch      : batch_size=" << cfg.batch_size
                          << " | total_T=" << total_T
                          << " | stage_a_ms=" << std::setprecision(3) << binf.stage_a_ms
                          << " | stage_b_ms=" << binf.stage_b_ms
                          << " | prove_ms=" << binf.prove_ms
                          << " | tok_per_s=" << std::setprecision(2) << tok_per_s << "\n"
                          << "  BatchProof      : proof_mib=" << std::setprecision(3) << proof_mib
                          << " | mib_per_req=" << mib_per_req
                          << " | ZKP-MFU=" << zkp_mfu_pct << "%"
                          << " (" << std::setprecision(2) << achieved_gfp_s
                          << " G-Fp-Op/s, est " << batch_gfp_ops << " G-Fp-Op)\n"
                          << "  VerifyBatch     : 1T=" << std::setprecision(2) << v1_ms << " ms"
                          << " | 32T=" << v32_ms << " ms\n"
                          << "  BatchSummary    : batch_size=" << cfg.batch_size
                          << " total_T=" << total_T
                          << " stage_a_ms=" << std::setprecision(3) << binf.stage_a_ms
                          << " stage_b_ms=" << binf.stage_b_ms
                          << " prove_ms=" << binf.prove_ms
                          << " tok_per_s=" << std::setprecision(2) << tok_per_s
                          << " proof_mib=" << std::setprecision(3) << proof_mib
                          << " mib_per_req=" << mib_per_req
                          << " peak_vram_gib=" << std::setprecision(2) << peak_vram_gib
                          << " peak_ram_gib=" << peak_ram_gib << "\n";
            }
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  Memory          : Peak GPU VRAM=" << peak_vram_gib
                  << " GiB | Peak Host RSS (VmHWM)=" << query_host_vmhwm_gib() << " GiB\n";
    }
    std::cout << "================================================================================\n";
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path tmp_root =
        fs::temp_directory_path() /
        ("archzkp_bench_mfu_" +
         std::to_string(
#if !defined(_WIN32)
             static_cast<uint64_t>(::getpid())
#else
             static_cast<uint64_t>(
                 std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFULL)
#endif
             ));

    try {
        const auto hw = detect_hardware_spec();
        if (argc <= 1) {
            const auto env_arena = parse_env_bool("ARCHZKP_BENCH_GPU_ARENA");
            const GpuArenaScope smoke_arena(env_arena.value_or(is_prover_gpu_arena_enabled()));
            fs::remove_all(tmp_root);
            fs::create_directories(tmp_root);
            run_fast_smoke_test(hw, tmp_root);
            fs::remove_all(tmp_root);
            return 0;
        }

        bool bench_mode = false;
        BenchConfig cfg;

        // Apply environment defaults before CLI argument overrides.
        if (const auto env_arena = parse_env_bool("ARCHZKP_BENCH_GPU_ARENA"); env_arena.has_value()) {
            cfg.gpu_arena = *env_arena;
        }
        if (const auto env_batch = parse_env_u32("ARCHZKP_BENCH_BATCH"); env_batch.has_value()) {
            if (*env_batch == 0U || *env_batch > MAX_BATCH_INFER_SIZE) {
                throw std::invalid_argument(
                    "ARCHZKP_BENCH_BATCH must be in [1, " +
                    std::to_string(MAX_BATCH_INFER_SIZE) + "]");
            }
            cfg.batch_size = *env_batch;
        }
        if (const auto env_t = parse_env_u32("ARCHZKP_BENCH_T"); env_t.has_value()) {
            if (*env_t < 2U) {
                throw std::invalid_argument("ARCHZKP_BENCH_T must be >= 2");
            }
            cfg.seq_len_override = *env_t;
        }

        auto need_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value for ") + flag);
            }
            return std::string(argv[++i]);
        };

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--bench") {
                bench_mode = true;
            } else if (arg == "--tier") {
                cfg.tier_id = need_arg(i, "--tier");
            } else if (arg == "--model") {
                cfg.model_path = need_arg(i, "--model");
            } else if (arg == "--tokenizer") {
                cfg.tok_path = need_arg(i, "--tokenizer");
            } else if (arg == "--cases") {
                cfg.cases = parse_cases_list(need_arg(i, "--cases"));
            } else if (arg == "--seq-len") {
                const uint32_t t_val = parse_u32_strict(need_arg(i, "--seq-len"), "--seq-len");
                if (t_val < 2U) {
                    throw std::invalid_argument("--seq-len must be >= 2");
                }
                cfg.seq_len_override = t_val;
            } else if (arg == "--batch") {
                const uint32_t b_val = parse_u32_strict(need_arg(i, "--batch"), "--batch");
                if (b_val == 0U || b_val > MAX_BATCH_INFER_SIZE) {
                    throw std::invalid_argument(
                        "--batch must be in [1, " + std::to_string(MAX_BATCH_INFER_SIZE) + "]");
                }
                cfg.batch_size = b_val;
            } else if (arg == "--regime") {
                cfg.regime_str = need_arg(i, "--regime");
            } else if (arg == "--pow-bits") {
                cfg.pow_bits = parse_u32_strict(need_arg(i, "--pow-bits"), "--pow-bits");
            } else if (arg == "--active-mm") {
                cfg.active_mm_target = parse_u32_strict(need_arg(i, "--active-mm"), "--active-mm");
            } else if (arg == "--gpu-arena") {
                cfg.gpu_arena = true;
            } else if (arg == "--no-gpu-arena") {
                cfg.gpu_arena = false;
            } else if (arg == "--gen-witness-only") {
                cfg.gen_witness_only = true;
            } else if (arg == "--fast-test") {
                cfg.fast_test = true;
            } else if (arg == "--cpu-only") {
                cfg.prefer_cuda = false;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        fs::remove_all(tmp_root);
        fs::create_directories(tmp_root);

        if (!bench_mode) {
            const GpuArenaScope smoke_arena(cfg.gpu_arena.value_or(is_prover_gpu_arena_enabled()));
            run_fast_smoke_test(hw, tmp_root);
        } else {
            if (cfg.cases.empty()) {
                if (cfg.seq_len_override > 0U) {
                    const uint32_t p_len = std::max(1U, cfg.seq_len_override / 4U);
                    const uint32_t r_len = cfg.seq_len_override - p_len;
                    cfg.cases = {{p_len, std::max(1U, r_len)}};
                } else {
                    cfg.cases = {{16U, 48U}, {64U, 192U}};
                }
            }
            run_full_benchmark(cfg, hw, tmp_root);
        }

        fs::remove_all(tmp_root);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_bench_mfu: " << e.what() << "\n";
        std::error_code ec;
        fs::remove_all(tmp_root, ec);
        return 1;
    }
}
