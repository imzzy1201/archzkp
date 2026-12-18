#pragma once

#include "archzkp/common/types.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace archzkp {

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr bool is_pow2_u64(uint64_t x) {
    return x > 0 && (x & (x - 1ULL)) == 0ULL;
}

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t next_pow2_u64(uint64_t x) {
    if (x <= 1ULL) return 1ULL;
    if (x > (1ULL << 63)) {
#if defined(__CUDA_ARCH__)
        __trap();
        return 0ULL;
#else
        throw std::overflow_error("next_pow2_u64 overflow: x > 2^63");
#endif
    }
    uint64_t p = 1ULL;
    while (p < x) {
        p <<= 1U;
    }
    return p;
}

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint32_t log2_exact_u64(uint64_t x) {
    if (!is_pow2_u64(x)) {
#if defined(__CUDA_ARCH__)
        __trap();
        return 0U;
#else
        throw std::invalid_argument("log2_exact_u64 requires an exact non-zero power of 2");
#endif
    }
    uint32_t k = 0;
    while (k < 63U && (1ULL << k) < x) {
        ++k;
    }
    return k;
}

struct TierConfig {
    std::string tier_id;
    uint32_t S_cap;       // Total activation drawers (power of 2)
    uint32_t D;           // Tile column width (16 for TINY/SMALL, 128 for 0.5B/1.5B/3B/8B)
    uint32_t R_cap;       // Static D x D weight block capacity
    uint32_t I_mm;        // LinearPool micro-op capacity
    uint32_t N_lin;       // LinearPool output slot capacity
    uint32_t B_norm;      // RMSNorm slot capacity
    uint32_t G_norm;      // RMSNorm group capacity (>= B_norm)
    uint32_t B_swiglu;    // SwiGLU slot capacity
    uint32_t B_rope;      // RoPE slot capacity
    uint32_t B_attn;      // Single-head AttentionPool capacity
    uint32_t B_emb_max;   // EmbedPool max drawer width
    uint32_t T_max;       // Max public context window
    uint32_t Q_rep_default;  // Default online query quota per re-blinded replica

    uint32_t F_max() const noexcept { return 65536U / D; }
    uint32_t C_norm_max() const noexcept { return 32768U / D; }

    static TierConfig get(const std::string& id) {
        if (id == "TINY") {
            return TierConfig{
                "TINY",
                /*S_cap=*/128,
                /*D=*/16,
                /*R_cap=*/2048,
                /*I_mm=*/2048,
                /*N_lin=*/128,
                /*B_norm=*/32,
                /*G_norm=*/32,
                /*B_swiglu=*/32,
                /*B_rope=*/16,
                /*B_attn=*/8,
                /*B_emb_max=*/16,
                /*T_max=*/256,
                /*Q_rep_default=*/64,
            };
        }
        if (id == "SMALL") {
            return TierConfig{
                "SMALL",
                /*S_cap=*/512,
                /*D=*/16,
                /*R_cap=*/2048,
                /*I_mm=*/2048,
                /*N_lin=*/512,
                /*B_norm=*/128,
                /*G_norm=*/128,
                /*B_swiglu=*/64,
                /*B_rope=*/64,
                /*B_attn=*/64,
                /*B_emb_max=*/16,
                /*T_max=*/512,
                /*Q_rep_default=*/256,
            };
        }
        if (id == "0.5B") {
            // Fits Qwen2.5-0.5B, Qwen3-0.6B (R_cap = 2^16 -> 8 GiB Tree 0)
            return TierConfig{
                "0.5B",
                /*S_cap=*/8192,
                /*D=*/128,
                /*R_cap=*/65536,
                /*I_mm=*/65536,
                /*N_lin=*/8192,
                /*B_norm=*/2048,
                /*G_norm=*/2048,
                /*B_swiglu=*/1024,
                /*B_rope=*/1024,
                /*B_attn=*/512,
                /*B_emb_max=*/32,
                /*T_max=*/262144,
                /*Q_rep_default=*/4096,
            };
        }
        if (id == "1.5B") {
            // Fits Llama-3.2-1B, Qwen2.5-1.5B, Qwen3-1.7B (R_cap = 2^17 -> 16 GiB Tree 0)
            return TierConfig{
                "1.5B",
                /*S_cap=*/16384,
                /*D=*/128,
                /*R_cap=*/131072,
                /*I_mm=*/131072,
                /*N_lin=*/8192,
                /*B_norm=*/2048,
                /*G_norm=*/2048,
                /*B_swiglu=*/2048,
                /*B_rope=*/1024,
                /*B_attn=*/512,
                /*B_emb_max=*/32,
                /*T_max=*/262144,
                /*Q_rep_default=*/4096,
            };
        }
        if (id == "3B") {
            // Fits Qwen2.5-3B, Llama-3.2-3B, Ministral-3-3B (R_cap = 2^18 -> 32 GiB Tree 0)
            return TierConfig{
                "3B",
                /*S_cap=*/16384,
                /*D=*/128,
                /*R_cap=*/262144,
                /*I_mm=*/262144,
                /*N_lin=*/16384,
                /*B_norm=*/2048,
                /*G_norm=*/2048,
                /*B_swiglu=*/4096,
                /*B_rope=*/2048,
                /*B_attn=*/1024,
                /*B_emb_max=*/32,
                /*T_max=*/262144,
                /*Q_rep_default=*/4096,
            };
        }
        if (id == "8B") {
            // Fits Qwen3-4B, Llama-2-7B, Mistral-7B, Qwen2.5-7B, Llama-3.1-8B, Ministral-8B, Qwen3-8B
            // (R_cap = 2^19 -> 64 GiB Tree 0; tightened N_lin/B_norm/G_norm/B_rope/B_emb_max cut Tree 1 by 31.4%)
            return TierConfig{
                "8B",
                /*S_cap=*/32768,
                /*D=*/128,
                /*R_cap=*/524288,
                /*I_mm=*/524288,
                /*N_lin=*/16384,
                /*B_norm=*/4096,
                /*G_norm=*/4096,
                /*B_swiglu=*/8192,
                /*B_rope=*/2048,
                /*B_attn=*/2048,
                /*B_emb_max=*/64,
                /*T_max=*/262144,
                /*Q_rep_default=*/4096,
            };
        }
        throw std::invalid_argument("Unknown tier_id: " + id + " (expected TINY, SMALL, 0.5B, 1.5B, 3B, or 8B)");
    }
};

struct RegimeParams {
    SecurityRegime regime;
    uint32_t target_security_bits;    // 128 for production
    uint32_t rs_rate_inv;             // 8 -> rho = 1/8 for static trees (Tree 0, Setup, Link)
    uint32_t pow_bits;                // Default 28 (or 24; 0 allowed only in non-128b unit-test presets)
    uint32_t q_pcs;                   // Sampled columns per static-rate PCS opening round
    uint32_t cap_depth;               // Fixed Merkle Cap-Layer depth = floor(log2(q_pcs))
    uint32_t periodic_mask_n_zk;      // Minimum periodic mask message width k_zk (e.g., 8192 -> n_zk_code >= rate * 8192)
    uint32_t code_switch_fold;        // Row folding factor per recursive round (16)
    uint32_t code_switch_base_limit;  // Stop recursion when message length <= 4096
    uint32_t num_ood_samples;         // 0 for OOD-free CA_D2 / STRICT_D3; 1 for JOHNSON_OOD ([BCHKS25] + 1 masked OOD sample)
    uint32_t online_rs_rate_inv = 4U; // 4 -> rho = 1/4 for online ephemeral trees (Tree 1, 2, 3, T_bridge)
    uint32_t online_q_pcs = 119U;     // Sampled columns per online-rate PCS opening round
    uint32_t online_cap_depth = 6U;   // Fixed Merkle Cap-Layer depth = floor(log2(online_q_pcs))

    ARCHZKP_HOST_DEV constexpr uint32_t rate_inv_for(bool is_online) const noexcept {
        return is_online ? online_rs_rate_inv : rs_rate_inv;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t q_pcs_for(bool is_online) const noexcept {
        return is_online ? online_q_pcs : q_pcs;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t cap_depth_for(bool is_online) const noexcept {
        return is_online ? online_cap_depth : cap_depth;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t per_opening_blinding_slots_for(bool is_online) const noexcept {
        return q_pcs_for(is_online) + num_ood_samples;
    }

    ARCHZKP_HOST_DEV constexpr bool is_online_rate(uint32_t rate_inv) const noexcept {
        return (online_rs_rate_inv != rs_rate_inv) && (rate_inv == online_rs_rate_inv);
    }

    ARCHZKP_HOST_DEV constexpr uint32_t q_pcs_for_rate(uint32_t rate_inv) const noexcept {
        return is_online_rate(rate_inv) ? online_q_pcs : q_pcs;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t cap_depth_for_rate(uint32_t rate_inv) const noexcept {
        return is_online_rate(rate_inv) ? online_cap_depth : cap_depth;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t per_opening_blinding_slots_for_rate(uint32_t rate_inv) const noexcept {
        return q_pcs_for_rate(rate_inv) + num_ood_samples;
    }

    ARCHZKP_HOST_DEV constexpr uint32_t needed_col_bits() const noexcept {
        return (134U > pow_bits) ? (134U - pow_bits) : 16U;
    }

    // Total per-row blinding slots consumed by a single static-rate PCS opening (q_pcs opened columns + num_ood_samples).
    // On ephemeral single-opening trees, online ood_evals is additionally masked by fresh ExtField B_{0,t},
    // so per_opening_blinding_slots() is strictly conservative.
    ARCHZKP_HOST_DEV constexpr uint32_t per_opening_blinding_slots() const noexcept {
        return q_pcs + num_ood_samples;
    }

    // Exact per-row base-field blinding tail length B_tail needed for a reusable static commitment with
    // `max_openings` PCS openings PLUS a commitment-time static OOD anchor at z_static in F_{P^3} \ F_P.
    // Theorem (Exact Rank N+3): For an F_P-row polynomial A_0[r](X), N = max_openings * q_pcs domain queries
    // in F_P* plus 1 static OOD evaluation at z_static in F_{P^3} \ F_P impose N + 3 F_P-linear equations.
    // Because the minimal polynomial m_{z_static}(X) in F_P[X] has exact degree 3, is irreducible over F_P,
    // and is coprime to X^{K_msg} * prod_i (X - x_i), the CRT map has exact full rank N + 3 over F_P.
    // Hence B_tail = max_openings * (q_pcs + num_ood_samples) + 3 * num_ood_samples >= N + 3 unconditionally!
    ARCHZKP_HOST_DEV constexpr uint64_t static_blinding_tail_for_openings(uint64_t max_openings) const noexcept {
        return max_openings * static_cast<uint64_t>(per_opening_blinding_slots()) +
               3ULL * static_cast<uint64_t>(num_ood_samples);
    }

    // Exact per-row blinding tail length B_tail needed for `max_openings` zero-knowledge PCS openings
    // (includes +3 * num_ood_samples static OOD anchor rank budget for reusable static trees).
    ARCHZKP_HOST_DEV constexpr uint64_t blinding_tail_for_openings(uint64_t max_openings) const noexcept {
        return static_blinding_tail_for_openings(max_openings);
    }

    // Effective online replica query capacity preserving the same B_tail budget as CA_D2 (128 slots/opening).
    // Always uses static per_opening_blinding_slots() (q_pcs + num_ood_samples) for Tree 0 quota headroom.
    static uint32_t effective_q_rep_for_budget(uint32_t base_q_rep_ca, const RegimeParams& rp) noexcept {
        constexpr uint64_t kCaSlotsPerOpening = 128ULL;
        const uint64_t base_openings = static_cast<uint64_t>(base_q_rep_ca) + 1ULL;  // 1 link + Q_rep online
        const uint64_t slots = static_cast<uint64_t>(rp.per_opening_blinding_slots());
        const uint64_t anchor_slots = 3ULL * static_cast<uint64_t>(rp.num_ood_samples);
        if (slots == 0ULL) return base_q_rep_ca;
        const uint64_t budget = base_openings * kCaSlotsPerOpening;
        if (budget <= anchor_slots) return 1U;
        const uint64_t eff_openings = (budget - anchor_slots) / slots;
        return (eff_openings > 1ULL) ? static_cast<uint32_t>(eff_openings - 1ULL) : 1U;
    }

    // Proven continuous proximity radius delta(regime, rho_eff) for effective rate rho_eff = L / n_code in (0, 1):
    //   - CA_D2:       (1 - rho_eff) / 2                                     [BCIKS20] Thm 1.2 (unique decoding)
    //   - STRICT_D3:   (1 - rho_eff) / 3                                     [AHIV17] / Ligerito elementary bound
    //   - JOHNSON_OOD: 1 - (17/16) * sqrt(rho_eff) (eta = sqrt(rho_eff)/16)  [BCHKS25] Thm 4.6 Johnson list decoding (m=8)
    static double proximity_delta_rho(SecurityRegime reg, double rho_eff) {
        if (!(rho_eff > 0.0 && rho_eff < 1.0)) {
            throw std::invalid_argument("rho_eff must lie strictly in (0, 1)");
        }
        switch (reg) {
            case SecurityRegime::CA_D2:
                return (1.0 - rho_eff) / 2.0;
            case SecurityRegime::STRICT_D3:
                return (1.0 - rho_eff) / 3.0;
            case SecurityRegime::JOHNSON_OOD: {
                const double sqrt_rho = std::sqrt(rho_eff);
                const double d = 1.0 - (17.0 / 16.0) * sqrt_rho;
                return (d > 0.0) ? d : 0.0;
            }
        }
        throw std::invalid_argument("Unknown SecurityRegime");
    }

    static double proximity_delta(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (rate_inv < 2U) {
            throw std::invalid_argument("rs_rate_inv must be >= 2");
        }
        return proximity_delta_rho(reg, 1.0 / static_cast<double>(rate_inv));
    }

    // Johnson slack parameter eta = sqrt(rho_eff) / 16 (m = 8 >= 3; 0.0 for OOD-free regimes).
    static double johnson_eta_rho(SecurityRegime reg, double rho_eff) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 0.0;
        if (!(rho_eff > 0.0 && rho_eff < 1.0)) throw std::invalid_argument("rho_eff must lie strictly in (0, 1)");
        return std::sqrt(rho_eff) / 16.0;
    }

    static double johnson_eta(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 0.0;
        if (rate_inv < 2U) throw std::invalid_argument("rs_rate_inv must be >= 2");
        return johnson_eta_rho(reg, 1.0 / static_cast<double>(rate_inv));
    }

    // Proven [BCHKS25] / Guruswami-Sudan Johnson list-size upper bound L <= ceil(1 / (2 * eta * sqrt(rho_eff)))
    // (at eta = sqrt(rho_eff)/16: L <= ceil(8 / rho_eff); 1 for unique-decoding regimes).
    static uint32_t johnson_list_size_bound_rho(SecurityRegime reg, double rho_eff) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 1U;
        if (!(rho_eff > 0.0 && rho_eff < 1.0)) throw std::invalid_argument("rho_eff must lie strictly in (0, 1)");
        return static_cast<uint32_t>(std::ceil(8.0 / rho_eff));
    }

    static uint32_t johnson_list_size_bound(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 1U;
        if (rate_inv < 2U) throw std::invalid_argument("rs_rate_inv must be >= 2");
        return johnson_list_size_bound_rho(reg, 1.0 / static_cast<double>(rate_inv));
    }

    // Exact log2 upper bound on [BCIKS20] Theorem 4.1 / [BCHKS25] Theorem 4.6 algebraic Mutual Correlated
    // Agreement (MCA) error over E = F_{P^3} (|E| = P^3 ~= 2^192) for domain size n_code <= 2^32 and
    // effective rate rho_eff = L / n_code in (0, 1).
    // With slack eta = sqrt(rho_eff) / (2 * m) = sqrt(rho_eff) / 16 (so m = 8 >= 3):
    //   eps_MCA <= ((m + 1/2)^7 / (3 * rho_eff^(3/2))) * n_code / |E|
    // Plus 1 masked/static OOD deep-algebraic collision bound: L^2 * (rho_eff * n_code) / (2 * (|E| - n_code)).
    // Strictly > 135 bits at n_code <= 2^32 (and clears > 128-bit Batch<=256 MCA union bound at n <= 2^30)!
    static double johnson_algebraic_soundness_bits_rho(uint64_t max_n_code, double rho_eff) {
        if (max_n_code == 0ULL || !(rho_eff > 0.0 && rho_eff < 1.0)) {
            throw std::invalid_argument("Invalid max_n_code or rho_eff");
        }
        const double log2_E = 3.0 * std::log2(static_cast<double>(GOLDILOCKS_P));  // ~192.000 bits
        const double log2_n = std::log2(static_cast<double>(max_n_code));
        // [BCIKS20] Thm 4.1 / [BCHKS25] Thm 4.6 with m = 8 (eta = sqrt(rho_eff) / 16):
        const double log2_mca_num =
            7.0 * std::log2(8.5) - std::log2(3.0) + log2_n - 1.5 * std::log2(rho_eff);
        const double mca_bits = log2_E - log2_mca_num;

        // 1 masked/static OOD sample pairwise list collision bound: L^2 * L_poly / (2 * (|E| - n_code))
        const double L = static_cast<double>(johnson_list_size_bound_rho(SecurityRegime::JOHNSON_OOD, rho_eff));
        const double l_poly = static_cast<double>(max_n_code) * rho_eff;
        const double log2_ood_num = 2.0 * std::log2(L) + std::log2(l_poly) - 1.0;
        const double ood_bits = log2_E - log2_ood_num;

        // Combined algebraic error eps_alg = 2^(-mca_bits) + 2^(-ood_bits)
        const double min_b = (mca_bits < ood_bits) ? mca_bits : ood_bits;
        const double max_b = (mca_bits < ood_bits) ? ood_bits : mca_bits;
        return min_b - std::log2(1.0 + std::pow(2.0, min_b - max_b));
    }

    static double johnson_algebraic_soundness_bits(uint64_t max_n_code, uint32_t rate_inv = 8U) {
        if (max_n_code == 0ULL || rate_inv < 2U) {
            throw std::invalid_argument("Invalid max_n_code or rate_inv");
        }
        return johnson_algebraic_soundness_bits_rho(max_n_code, 1.0 / static_cast<double>(rate_inv));
    }

    static RegimeParams make_production(SecurityRegime reg, uint32_t pow_bits = 28) {
        if (pow_bits > 32) {
            throw std::invalid_argument("pow_bits must be <= 32");
        }
        const uint32_t rate_inv = 8U;         // Static trees: rho = 1/8 (effective rho_eff <= 1.08 / 8 = 0.135)
        const uint32_t online_rate_inv = 4U;  // Online trees: rho = 1/4
        const uint32_t base_limit = 4096U;
        const uint32_t ood = (reg == SecurityRegime::JOHNSON_OOD) ? 1U : 0U;
        // 128-bit target + 6-bit union/discrete slack (<= 46 RS domains across Setup+Link+Online + 1/n_r discrete gap)
        const uint32_t needed_col_bits = (134U > pow_bits) ? (134U - pow_bits) : 16U;

        auto floor_log2_u32 = [](uint32_t v) noexcept -> uint32_t {
            uint32_t h = 0U;
            while ((1U << (h + 1U)) <= v) {
                ++h;
            }
            return h;
        };

        // Static tree query count against worst-case static effective rate rho_eff = 1.08 / 8.0 = 0.135
        // (e.g. JOHNSON_OOD pow=28 -> q_pcs = 79, cap_depth = 6).
        const double rho_static_eff = 1.08 / static_cast<double>(rate_inv);
        const double delta_static = proximity_delta_rho(reg, rho_static_eff);
        const double bits_per_col_static = -std::log2(1.0 - delta_static);
        const uint32_t q_static =
            static_cast<uint32_t>(std::ceil(static_cast<double>(needed_col_bits) / bits_per_col_static));
        const uint32_t h_static = floor_log2_u32(q_static);

        // Online tree query count solved to exact fixed point at k_min = code_switch_base_limit = 4096:
        //   rho_eff(q) = (k_min + (q + ood)) / (online_rate_inv * k_min)
        //   ceil(needed_col_bits / (-log2(1 - proximity_delta_rho(reg, rho_eff(q))))) <= q
        // (e.g. JOHNSON_OOD pow=28 -> exact fixed point online_q_pcs = 119, online_cap_depth = 6).
        uint32_t q_online = 1U;
        for (uint32_t iter = 0U; iter < 64U; ++iter) {
            const double rho_online =
                (static_cast<double>(base_limit) + static_cast<double>(q_online + ood)) /
                (static_cast<double>(online_rate_inv) * static_cast<double>(base_limit));
            const double delta_online = proximity_delta_rho(reg, rho_online);
            if (!(delta_online > 0.0)) {
                throw std::runtime_error("Online RS rate fixed point failed to converge");
            }
            const double bits_per_col_online = -std::log2(1.0 - delta_online);
            const uint32_t req =
                static_cast<uint32_t>(std::ceil(static_cast<double>(needed_col_bits) / bits_per_col_online));
            if (req <= q_online) {
                break;
            }
            q_online = req;
        }
        const uint32_t h_online = floor_log2_u32(q_online);

        return RegimeParams{
            /*regime=*/reg,
            /*target_security_bits=*/128U,
            /*rs_rate_inv=*/rate_inv,
            /*pow_bits=*/pow_bits,
            /*q_pcs=*/q_static,
            /*cap_depth=*/h_static,
            /*periodic_mask_n_zk=*/8192U,
            /*code_switch_fold=*/16U,
            /*code_switch_base_limit=*/base_limit,
            /*num_ood_samples=*/ood,
            /*online_rs_rate_inv=*/online_rate_inv,
            /*online_q_pcs=*/q_online,
            /*online_cap_depth=*/h_online,
        };
    }

    // Fast unit-test preset (reduced static q_pcs=24, online_q_pcs=28, pow_bits=8) explicitly tagged target_security_bits=0
    static RegimeParams make_fast_test(SecurityRegime reg = SecurityRegime::CA_D2) {
        const uint32_t ood = (reg == SecurityRegime::JOHNSON_OOD) ? 1U : 0U;
        return RegimeParams{
            /*regime=*/reg,
            /*target_security_bits=*/0U,
            /*rs_rate_inv=*/8U,
            /*pow_bits=*/8U,
            /*q_pcs=*/24U,
            /*cap_depth=*/4U,
            /*periodic_mask_n_zk=*/512U,
            /*code_switch_fold=*/16U,
            /*code_switch_base_limit=*/256U,
            /*num_ood_samples=*/ood,
            /*online_rs_rate_inv=*/4U,
            /*online_q_pcs=*/28U,
            /*online_cap_depth=*/4U,
        };
    }
};

struct TokenizerDims {
    uint32_t V_tok;
    uint32_t D;
    uint32_t B_tok;
    uint32_t B_V;
    uint32_t V_pad;

    static TokenizerDims from_v_tok(uint32_t v_tok, uint32_t D) {
        if (v_tok == 0 || D == 0 || !is_pow2_u64(D)) {
            throw std::invalid_argument("Invalid V_tok or tile width D");
        }
        const uint64_t b_tok_u64 = (static_cast<uint64_t>(v_tok) + static_cast<uint64_t>(D) - 1ULL) / static_cast<uint64_t>(D);
        const uint64_t b_v_u64 = next_pow2_u64(b_tok_u64);
        const uint64_t v_pad_u64 = b_v_u64 * static_cast<uint64_t>(D);
        if (b_tok_u64 > 0xFFFFFFFFULL || b_v_u64 > 0xFFFFFFFFULL || v_pad_u64 > 0xFFFFFFFFULL) {
            throw std::overflow_error("TokenizerDims overflowed uint32_t bounds");
        }
        return TokenizerDims{
            v_tok,
            D,
            static_cast<uint32_t>(b_tok_u64),
            static_cast<uint32_t>(b_v_u64),
            static_cast<uint32_t>(v_pad_u64),
        };
    }
};

struct SessionDims {
    uint32_t prompt_len;
    uint32_t response_len;
    uint32_t L_seq;    // prompt_len + response_len - 1
    uint32_t T;        // next_pow2(max(L_seq, 2))
    uint32_t K_pad;    // next_pow2(max(response_len, 1)) for output-only Greedy & LM Head
    uint64_t T_tri;    // next_pow2(T * (T + 1) / 2) for causal lower-triangular AttentionPool (64-bit for T >= 65536!)

    static SessionDims compute(uint32_t prompt_len, uint32_t response_len, uint32_t T_max) {
        if (prompt_len == 0 || response_len == 0) {
            throw std::invalid_argument("prompt_len and response_len must be >= 1");
        }
        const uint64_t total_tokens = static_cast<uint64_t>(prompt_len) + static_cast<uint64_t>(response_len);
        if (total_tokens > static_cast<uint64_t>(T_max)) {
            throw std::invalid_argument("prompt_len + response_len exceeds tier T_max");
        }
        const uint64_t l_seq_u64 = total_tokens - 1ULL;
        const uint64_t t_u64 = next_pow2_u64(l_seq_u64 < 2ULL ? 2ULL : l_seq_u64);
        const uint64_t k_pad_u64 = next_pow2_u64(static_cast<uint64_t>(response_len));
        if (l_seq_u64 > 0xFFFFFFFFULL || t_u64 > 0xFFFFFFFFULL || k_pad_u64 > 0xFFFFFFFFULL) {
            throw std::overflow_error("SessionDims T/K_pad overflowed uint32_t bounds");
        }
        const uint64_t tri_raw = (t_u64 * (t_u64 + 1ULL)) / 2ULL;
        const uint64_t t_tri = next_pow2_u64(tri_raw);
        return SessionDims{
            prompt_len,
            response_len,
            static_cast<uint32_t>(l_seq_u64),
            static_cast<uint32_t>(t_u64),
            static_cast<uint32_t>(k_pad_u64),
            t_tri,
        };
    }
};

}  // namespace archzkp
