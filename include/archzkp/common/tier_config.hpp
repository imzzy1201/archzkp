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
    uint32_t rs_rate_inv;             // 8 -> rho = 1/8
    uint32_t pow_bits;                // Default 28 (or 24; 0 allowed only in non-128b unit-test presets)
    uint32_t q_pcs;                   // Sampled columns per PCS opening round
    uint32_t cap_depth;               // Fixed Merkle Cap-Layer depth = floor(log2(q_pcs))
    uint32_t periodic_mask_n_zk;      // Minimum periodic mask message width k_zk (e.g., 8192 -> n_zk_code >= 8 * 8192)
    uint32_t code_switch_fold;        // Row folding factor per recursive round (16)
    uint32_t code_switch_base_limit;  // Stop recursion when message length <= 4096
    uint32_t num_ood_samples;         // 0 for OOD-free CA_D2 / STRICT_D3; 1 for JOHNSON_OOD ([BCHKS25] + 1 masked OOD sample)

    // Total per-row blinding slots consumed by a single ephemeral PCS opening (q_pcs opened columns + num_ood_samples).
    // On ephemeral single-opening trees, online ood_evals is additionally masked by fresh ExtField B_{0,t},
    // so per_opening_blinding_slots() is strictly conservative:
    //   CA_D2:       128 + 0 = 128 slots/opening
    //   STRICT_D3:   214 + 0 = 214 slots/opening
    //   JOHNSON_OOD:  75 + 1 =  76 slots/opening (1.68x blinding/quota headroom vs CA_D2!)
    ARCHZKP_HOST_DEV constexpr uint32_t per_opening_blinding_slots() const noexcept {
        return q_pcs + num_ood_samples;
    }

    // Exact per-row base-field blinding tail length B_tail needed for a reusable static commitment with
    // `max_openings` PCS openings PLUS a commitment-time static OOD anchor at z_static in F_{P^3} \ F_P.
    // Theorem (Exact Rank N+3): For an F_P-row polynomial A_0[r](X), N = max_openings * q_pcs domain queries
    // in F_P* plus 1 static OOD evaluation at z_static in F_{P^3} \ F_P impose N + 3 F_P-linear equations.
    // Because the minimal polynomial m_{z_static}(X) in F_P[X] has exact degree 3, is irreducible over F_P,
    // and is coprime to X^{K_data} * prod_i (X - x_i), the CRT map has exact full rank N + 3 over F_P.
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
    // For JOHNSON_OOD (76 slots/opening + 3 static OOD rank slots), this scales Q_rep_default from 4096 -> 6899 on 1B/8B
    // (6900 * 76 + 3 = 524,403 <= 4097 * 128 = 524,416).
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

    // Proven continuous proximity radius delta(regime, rate_inv):
    //   - CA_D2:       (1 - rho) / 2                           [BCIKS20] Thm 1.2 (unique decoding)
    //   - STRICT_D3:   (1 - rho) / 3                           [AHIV17] / Ligerito elementary bound
    //   - JOHNSON_OOD: 1 - sqrt(rho) - eta, eta = sqrt(rho)/20 [BCHKS25] Thm 4.6 Johnson list decoding
    static double proximity_delta(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (rate_inv < 2U) {
            throw std::invalid_argument("rs_rate_inv must be >= 2");
        }
        const double rho = 1.0 / static_cast<double>(rate_inv);
        switch (reg) {
            case SecurityRegime::CA_D2:
                return (1.0 - rho) / 2.0;          // 7/16 = 0.43750000 -> 0.83007 bits/col
            case SecurityRegime::STRICT_D3:
                return (1.0 - rho) / 3.0;          // 7/24 = 0.29166667 -> 0.49750 bits/col
            case SecurityRegime::JOHNSON_OOD: {
                // Match whir/src/decoding.rs & LITERATURE_SURVEY.md §II.1:
                //   eta = sqrt(rho) / 20 => delta = 1 - 1.05 * sqrt(rho)
                //   At rho = 1/8: sqrt(rho) = 0.35355339, eta = 0.01767767,
                //   delta = 0.62876894, -log2(1 - delta) = 1.42961067 bits/col.
                const double sqrt_rho = std::sqrt(rho);
                const double eta = sqrt_rho / 20.0;
                return 1.0 - sqrt_rho - eta;
            }
        }
        throw std::invalid_argument("Unknown SecurityRegime");
    }

    // Johnson slack parameter eta = sqrt(rho) / 20 (0.0 for OOD-free regimes).
    static double johnson_eta(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 0.0;
        if (rate_inv < 2U) throw std::invalid_argument("rs_rate_inv must be >= 2");
        return std::sqrt(1.0 / static_cast<double>(rate_inv)) / 20.0;
    }

    // Proven [BCHKS25] / Guruswami-Sudan Johnson list-size upper bound L <= ceil(1 / (2 * eta * sqrt(rho)))
    // (at eta = sqrt(rho)/20: L <= ceil(10 / rho) = 80 for rho = 1/8; 1 for unique-decoding regimes).
    static uint32_t johnson_list_size_bound(SecurityRegime reg, uint32_t rate_inv = 8U) {
        if (reg != SecurityRegime::JOHNSON_OOD) return 1U;
        if (rate_inv < 2U) throw std::invalid_argument("rs_rate_inv must be >= 2");
        const double rho = 1.0 / static_cast<double>(rate_inv);
        const double eta = std::sqrt(rho) / 20.0;
        return static_cast<uint32_t>(std::ceil(1.0 / (2.0 * eta * std::sqrt(rho))));
    }

    // Exact log2 upper bound on [BCIKS20] Theorem 4.1 / [BCHKS25] Theorem 4.6 algebraic Mutual Correlated
    // Agreement (MCA) error over E = F_{P^3} (|E| = P^3 ~= 2^192) for domain size n_code <= 2^32.
    // With slack eta = sqrt(rho) / (2 * m) = sqrt(rho) / 20 (so m = 10 >= 3):
    //   eps_MCA <= ((m + 1/2)^7 / (3 * rho^(3/2))) * n_code / |E|
    //            = (10.5^7 / 3) * n_code * rho^(-1.5) / P^3  (~= 2^(-133.34) at n_code = 2^32, rho = 1/8).
    // Plus 1 masked/static OOD deep-algebraic collision bound: L^2 * k_msg / (2 * (|E| - n_code)).
    // Returns negative log2 error (bits of algebraic soundness), strictly > 133 bits at n_code = 2^32!
    static double johnson_algebraic_soundness_bits(uint64_t max_n_code, uint32_t rate_inv = 8U) {
        if (max_n_code == 0ULL || rate_inv < 2U) {
            throw std::invalid_argument("Invalid max_n_code or rate_inv");
        }
        const double rho = 1.0 / static_cast<double>(rate_inv);
        const double log2_E = 3.0 * std::log2(static_cast<double>(GOLDILOCKS_P));  // ~192.000 bits
        const double log2_n = std::log2(static_cast<double>(max_n_code));
        // [BCIKS20] Thm 4.1 / [BCHKS25] Thm 4.6 with m = 10 (eta = sqrt(rho) / (2*m) = sqrt(rho) / 20):
        //   eps_MCA <= (10.5^7 / (3 * rho^1.5)) * n_code / |E|
        const double log2_mca_num =
            7.0 * std::log2(10.5) - std::log2(3.0) + log2_n - 1.5 * std::log2(rho);
        const double mca_bits = log2_E - log2_mca_num;

        // 1 masked/static OOD sample pairwise list collision bound: L^2 * k_msg / (2 * (|E| - n_code))
        const double L = static_cast<double>(johnson_list_size_bound(SecurityRegime::JOHNSON_OOD, rate_inv));
        const double k_msg = static_cast<double>(max_n_code) * rho;
        const double log2_ood_num = 2.0 * std::log2(L) + std::log2(k_msg) - 1.0;
        const double ood_bits = log2_E - log2_ood_num;

        // Combined algebraic error eps_alg = 2^(-mca_bits) + 2^(-ood_bits)
        const double min_b = (mca_bits < ood_bits) ? mca_bits : ood_bits;
        const double max_b = (mca_bits < ood_bits) ? ood_bits : mca_bits;
        return min_b - std::log2(1.0 + std::pow(2.0, min_b - max_b));
    }

    static RegimeParams make_production(SecurityRegime reg, uint32_t pow_bits = 28) {
        if (pow_bits > 32) {
            throw std::invalid_argument("pow_bits must be <= 32");
        }
        const uint32_t rate_inv = 8U;  // rho = 1/8
        const double delta = proximity_delta(reg, rate_inv);
        const double bits_per_col = -std::log2(1.0 - delta);
        // 128-bit target + 6-bit union/discrete slack (<= 46 RS domains across Setup+Link+Online + 1/n_r discrete gap)
        const uint32_t needed_col_bits = (134U > pow_bits) ? (134U - pow_bits) : 16U;
        const uint32_t q = static_cast<uint32_t>(std::ceil(static_cast<double>(needed_col_bits) / bits_per_col));
        uint32_t h = 0;
        while ((1U << (h + 1U)) <= q) {
            ++h;
        }
        const uint32_t ood = (reg == SecurityRegime::JOHNSON_OOD) ? 1U : 0U;
        return RegimeParams{
            /*regime=*/reg,
            /*target_security_bits=*/128U,
            /*rs_rate_inv=*/rate_inv,
            /*pow_bits=*/pow_bits,
            /*q_pcs=*/q,
            /*cap_depth=*/h,
            /*periodic_mask_n_zk=*/8192U,
            /*code_switch_fold=*/16U,
            /*code_switch_base_limit=*/4096U,
            /*num_ood_samples=*/ood,
        };
    }

    // Fast unit-test preset (reduced q_pcs=24, pow_bits=8) explicitly tagged target_security_bits=0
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
