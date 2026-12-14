#pragma once

#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/field/field.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace archzkp {

// ============================================================================
// Public-Shape Jagged PCS Packing Engine (ePrint 2025/917 — ARCHZKP-PROD-V2)
// ============================================================================
//
// Stacks heterogeneous-size public tables contiguously into minimal
// `m_rows_packed x k_data` master-tree rows WITHOUT per-table power-of-2
// rounding or sub-row alignment slack.
//
// CRITICAL RED LINE 1 (ARCHITECTURE-HIDING) INVARIANT:
//   Every table's `exact_elems` MUST depend STRICTLY on public parameters
//   (TierConfig, TokenizerDims::V_tok, SessionDims::T, SessionDims::K_pad) —
//   NEVER on private model structure (depth L, GQA ratio, hidden dim, or
//   `is_real` drawer occupancy). Private idle drawers remain 100% padded to
//   tier capacities; Jagged PCS eliminates ONLY public power-of-2 padding
//   (e.g., Qwen3 V_tok = 151,669 -> V_pad = 262,144 wasting 42.1%) and
//   inter-table sub-row alignment slack.

struct JaggedTableSpec {
    uint32_t table_id = 0;
    std::string name;
    uint64_t exact_elems = 0;  // Exact public element count (>= 1; need NOT be a power of 2)
    uint32_t log2_domain = 0;  // Optional explicit log2 domain >= ceil(log2(exact_elems)); 0 => auto

    static JaggedTableSpec make(uint32_t id, std::string tbl_name, uint64_t elems, uint32_t explicit_log2 = 0) {
        if (elems == 0ULL) {
            throw std::invalid_argument("JaggedTableSpec: exact_elems must be >= 1 for table '" + tbl_name + "'");
        }
        const uint32_t min_log2 = log2_exact_u64(next_pow2_u64(elems));
        if (explicit_log2 != 0U && explicit_log2 < min_log2) {
            throw std::invalid_argument("JaggedTableSpec: explicit log2_domain < ceil(log2(exact_elems))");
        }
        return JaggedTableSpec{
            id,
            std::move(tbl_name),
            elems,
            (explicit_log2 != 0U) ? explicit_log2 : min_log2,
        };
    }
};

struct JaggedTableSlice {
    uint32_t table_id = 0;
    std::string name;
    uint64_t exact_elems = 0;
    uint32_t log2_domain = 0;
    uint64_t start_offset = 0;       // Contiguous linear stream start offset [start_offset, end_offset)
    uint64_t end_offset = 0;         // start_offset + exact_elems
    uint64_t row_start = 0;          // start_offset / k_data
    uint64_t col_start = 0;          // start_offset % k_data
    uint64_t row_end_inclusive = 0;  // (end_offset - 1) / k_data
    uint64_t col_end_exclusive = 0;  // ((end_offset - 1) % k_data) + 1
    uint64_t num_rows_touched = 0;   // row_end_inclusive - row_start + 1

    bool operator==(const JaggedTableSlice&) const = default;
};

struct JaggedTableClaim {
    uint32_t table_id = 0;
    ExtField batch_weight = ExtField::one();
    std::vector<ExtField> r_table;  // LSB-first evaluation point (length == slice.log2_domain)
};

// ============================================================================
// Exact O(log N) Piecewise-Interval Multilinear Indicator & Shift Evaluator
// ============================================================================
//
// Evaluates the unique multilinear extension over E = F_{P^3} of the boolean
// piecewise-interval shift indicator:
//
//   idx_{s, L}(x, y) = 1[ x == s + y  AND  y < L ]
//
// for x in {0, 1}^{ell_dense} (LSB-first: r_dense[0] is bit 0) and
// y in {0, 1}^{ell_table} (LSB-first: r_table[0] is bit 0), where:
//   L >= 1,  s + L <= 2^{ell_dense},  L <= 2^{ell_table}.
//
// Mathematical construction (exact 4-state LSB-to-MSB carry/comparison DP):
//   At each bit k = 0 .. ell_dense - 1, track dp[carry][lt] over:
//     - carry in {0, 1}: addition carry-out from (s_{<k} + y_{<k})
//     - lt    in {0, 1}: indicator 1[ y_{<k} < L_{<k} ]
//   Since each variable r_dense[k] and r_table[k] enters linearly at bit k and
//   nowhere else, the output is strictly multilinear in (r_dense, r_table) and
//   equals 1[x == s + y && y < L] on every boolean point (x, y) — hence by
//   uniqueness of MLEs, it equals the exact MLE everywhere on E^{ell_dense} x E^{ell_table}
//   in <= 9 * ell_dense ExtField multiplications (0 heap allocations, CUDA-safe).

ARCHZKP_HOST_DEV inline ExtField eval_jagged_interval_eq_raw(
    const ExtField* r_dense,
    uint32_t ell_dense,
    uint64_t start_offset,
    uint64_t len,
    const ExtField* r_table,
    uint32_t ell_table) {
    if (ell_dense > 62U || ell_table > 62U || len == 0ULL) {
#if defined(__CUDA_ARCH__)
        __trap();
        return ExtField::zero();
#else
        throw std::invalid_argument("eval_jagged_interval_eq: invalid domain bit-width or zero length");
#endif
    }
    const uint64_t dense_cap = 1ULL << ell_dense;
    const uint64_t table_cap = 1ULL << ell_table;
    if (len > dense_cap || start_offset > (dense_cap - len) || len > table_cap) {
#if defined(__CUDA_ARCH__)
        __trap();
        return ExtField::zero();
#else
        throw std::invalid_argument("eval_jagged_interval_eq: interval [start_offset, start_offset + len) out of bounds");
#endif
    }

    // Initial state before bit 0: carry = 0, y_{<0} < L_{<0} is false (lt = 0).
    ExtField dp[2][2] = {
        {ExtField::one(), ExtField::zero()},
        {ExtField::zero(), ExtField::zero()},
    };

    const ExtField one = ExtField::one();
    for (uint32_t k = 0; k < ell_dense; ++k) {
        const uint32_t s_k = static_cast<uint32_t>((start_offset >> k) & 1ULL);
        const uint32_t L_k = static_cast<uint32_t>((len >> k) & 1ULL);
        const ExtField rx = r_dense[k];

        ExtField nxt[2][2] = {
            {ExtField::zero(), ExtField::zero()},
            {ExtField::zero(), ExtField::zero()},
        };

        if (k < ell_table) {
            const ExtField ry = r_table[k];
            // Precompute all 4 joint bit weights w[x_k][y_k] using 1 ExtField multiply:
            const ExtField w11 = rx * ry;
            const ExtField w10 = rx - w11;
            const ExtField w01 = ry - w11;
            const ExtField w00 = (one - rx) - w01;
            const ExtField w[2][2] = {{w00, w01}, {w10, w11}};

            for (uint32_t carry = 0; carry < 2U; ++carry) {
                for (uint32_t lt = 0; lt < 2U; ++lt) {
                    const ExtField cur = dp[carry][lt];
                    if (cur.is_zero()) continue;
                    for (uint32_t y_k = 0; y_k < 2U; ++y_k) {
                        const uint32_t sum = s_k + y_k + carry;
                        const uint32_t x_k = sum & 1U;
                        const uint32_t nc = sum >> 1U;
                        const uint32_t nl = (y_k < L_k) ? 1U : ((y_k == L_k) ? lt : 0U);
                        nxt[nc][nl] += cur * w[x_k][y_k];
                    }
                }
            }
        } else {
            // k >= ell_table => y_k == 0 deterministically with weight 1.
            const ExtField xw[2] = {one - rx, rx};
            for (uint32_t carry = 0; carry < 2U; ++carry) {
                for (uint32_t lt = 0; lt < 2U; ++lt) {
                    const ExtField cur = dp[carry][lt];
                    if (cur.is_zero()) continue;
                    const uint32_t sum = s_k + carry;
                    const uint32_t x_k = sum & 1U;
                    const uint32_t nc = sum >> 1U;
                    const uint32_t nl = (0U < L_k) ? 1U : ((0U == L_k) ? lt : 0U);
                    nxt[nc][nl] += cur * xw[x_k];
                }
            }
        }

        dp[0][0] = nxt[0][0];
        dp[0][1] = nxt[0][1];
        dp[1][0] = nxt[1][0];
        dp[1][1] = nxt[1][1];
    }

    // If len == 2^{ell_dense}, then start_offset == 0 and every y in [0, 2^{ell_dense}) satisfies y < len.
    // Otherwise bit ell_dense of len is 0, so y < len iff lt == 1 after bit ell_dense - 1.
    ExtField res = (len == dense_cap) ? (dp[0][0] + dp[0][1]) : dp[0][1];

    // If ell_table > ell_dense, all higher table bits y_k (k >= ell_dense) must be 0 since len <= 2^{ell_dense}.
    for (uint32_t k = ell_dense; k < ell_table; ++k) {
        res *= (one - r_table[k]);
    }
    return res;
}

inline ExtField eval_jagged_interval_eq(
    std::span<const ExtField> r_dense,
    uint64_t start_offset,
    uint64_t len,
    std::span<const ExtField> r_table) {
    return eval_jagged_interval_eq_raw(
        r_dense.data(),
        static_cast<uint32_t>(r_dense.size()),
        start_offset,
        len,
        r_table.data(),
        static_cast<uint32_t>(r_table.size()));
}

// Prefix multilinear equality table eq(point, y) for y in [0, len) in O(len) ExtField ops.
// Avoids materializing wasted zero-padding entries in [len, 2^{point.size()}).
inline std::vector<ExtField> build_eq_prefix(std::span<const ExtField> point, uint64_t len) {
    if (len == 0ULL) return {};
    if (point.size() > 62U || len > (1ULL << point.size())) {
        throw std::invalid_argument("build_eq_prefix: len exceeds 2^{point.size()}");
    }
    std::vector<ExtField> eq = {ExtField::one()};
    const ExtField one = ExtField::one();
    for (size_t bit = 0; bit < point.size(); ++bit) {
        const ExtField r = point[bit];
        const ExtField om = one - r;
        const size_t prev_n = eq.size();
        const uint64_t cap = std::min<uint64_t>(len, static_cast<uint64_t>(prev_n) * 2ULL);
        std::vector<ExtField> next(static_cast<size_t>(cap));
        for (size_t i = 0; i < prev_n && i < static_cast<size_t>(cap); ++i) {
            next[i] = eq[i] * om;
        }
        for (size_t i = 0; i < prev_n && (i + prev_n) < static_cast<size_t>(cap); ++i) {
            next[i + prev_n] = eq[i] * r;
        }
        eq = std::move(next);
    }
    return eq;
}

// 2D non-power-of-2 inner-dimension jagged indicator (e.g., Z_logit_k of shape K_pad x V_tok
// stored contiguously as K_pad rows of exact length V_tok starting at base_offset):
//   sum_{i=0}^{num_rows_2d - 1} eq(r_row2d, i) * idx_{base_offset + i * row_len, row_len}(r_dense, r_col2d)
// Runs in O(num_rows_2d * log2(N_dense)) ExtField ops.
inline ExtField eval_jagged_2d_strided_indicator(
    std::span<const ExtField> r_dense,
    uint64_t base_offset,
    uint64_t num_rows_2d,
    uint64_t row_len,
    std::span<const ExtField> r_row2d,
    std::span<const ExtField> r_col2d) {
    if (num_rows_2d == 0ULL || row_len == 0ULL) {
        throw std::invalid_argument("eval_jagged_2d_strided_indicator: num_rows_2d and row_len must be >= 1");
    }
    const auto eq_rows = build_eq_prefix(r_row2d, num_rows_2d);
    ExtField acc = ExtField::zero();
    for (uint64_t i = 0ULL; i < num_rows_2d; ++i) {
        const ExtField ind = eval_jagged_interval_eq(r_dense, base_offset + i * row_len, row_len, r_col2d);
        acc += eq_rows[static_cast<size_t>(i)] * ind;
    }
    return acc;
}

// ============================================================================
// Deterministic Public-Shape JaggedPackPlan
// ============================================================================

struct JaggedPackPlan {
    uint64_t k_data = 0;
    uint32_t log2_k_data = 0;
    uint64_t total_packed_elems = 0;
    uint64_t m_rows_packed = 0;
    uint64_t m_rows_pow2 = 0;
    uint32_t log2_m_rows = 0;
    uint32_t log2_dense_domain = 0;  // log2_k_data + log2_m_rows
    uint64_t dense_domain_size = 0;  // m_rows_pow2 * k_data
    std::vector<JaggedTableSlice> slices;

    bool operator==(const JaggedPackPlan&) const = default;

    static JaggedPackPlan build(std::span<const JaggedTableSpec> specs, uint64_t target_k_data) {
        if (specs.empty()) {
            throw std::invalid_argument("JaggedPackPlan::build: specs must not be empty");
        }
        if (!is_pow2_u64(target_k_data)) {
            throw std::invalid_argument("JaggedPackPlan::build: target_k_data must be a non-zero power of 2");
        }

        JaggedPackPlan plan;
        plan.k_data = target_k_data;
        plan.log2_k_data = log2_exact_u64(target_k_data);
        plan.slices.reserve(specs.size());

        uint64_t cursor = 0ULL;
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& sp = specs[i];
            if (sp.table_id != static_cast<uint32_t>(i)) {
                throw std::invalid_argument("JaggedPackPlan::build: table_id must be contiguous 0..N-1");
            }
            if (sp.exact_elems == 0ULL) {
                throw std::invalid_argument("JaggedPackPlan::build: exact_elems must be >= 1");
            }
            const uint32_t min_log2 = log2_exact_u64(next_pow2_u64(sp.exact_elems));
            const uint32_t dom_log2 = (sp.log2_domain == 0U) ? min_log2 : sp.log2_domain;
            if (dom_log2 < min_log2 || dom_log2 > 62U) {
                throw std::invalid_argument("JaggedPackPlan::build: invalid log2_domain for table " + sp.name);
            }
            if (cursor > (1ULL << 62) - sp.exact_elems) {
                throw std::overflow_error("JaggedPackPlan::build: total packed elements overflow");
            }

            const uint64_t start_off = cursor;
            const uint64_t end_off = cursor + sp.exact_elems;
            const uint64_t r_start = start_off / target_k_data;
            const uint64_t c_start = start_off % target_k_data;
            const uint64_t last_off = end_off - 1ULL;
            const uint64_t r_end = last_off / target_k_data;
            const uint64_t c_end_excl = (last_off % target_k_data) + 1ULL;

            plan.slices.push_back(JaggedTableSlice{
                sp.table_id,
                sp.name,
                sp.exact_elems,
                dom_log2,
                start_off,
                end_off,
                r_start,
                c_start,
                r_end,
                c_end_excl,
                r_end - r_start + 1ULL,
            });
            cursor = end_off;
        }

        plan.total_packed_elems = cursor;
        plan.m_rows_packed = (cursor + target_k_data - 1ULL) / target_k_data;
        if (plan.m_rows_packed == 0ULL) plan.m_rows_packed = 1ULL;
        plan.m_rows_pow2 = next_pow2_u64(plan.m_rows_packed);
        plan.log2_m_rows = log2_exact_u64(plan.m_rows_pow2);
        plan.log2_dense_domain = plan.log2_k_data + plan.log2_m_rows;
        if (plan.log2_dense_domain > 62U) {
            throw std::overflow_error("JaggedPackPlan::build: dense domain exceeds 2^62");
        }
        plan.dense_domain_size = plan.m_rows_pow2 * target_k_data;
        return plan;
    }

    const JaggedTableSlice& slice(uint32_t table_id) const {
        if (table_id >= slices.size()) {
            throw std::out_of_range("JaggedPackPlan::slice: table_id out of range");
        }
        return slices[table_id];
    }

    // Legacy V1 row count when every table is power-of-2 padded to 2^{log2_domain} and aligned
    // to multiples of min(2^{log2_domain}, k_data) inside master-tree rows (matching JointMatrixLayout::build).
    uint64_t legacy_pow2_aligned_rows() const noexcept {
        uint64_t cur_row = 0ULL;
        uint64_t cur_col = 0ULL;
        for (const auto& sl : slices) {
            const uint64_t pow2_elems = 1ULL << sl.log2_domain;
            if (pow2_elems >= k_data) {
                if (cur_col > 0ULL) {
                    ++cur_row;
                    cur_col = 0ULL;
                }
                cur_row += pow2_elems / k_data;
            } else {
                const uint64_t align = pow2_elems;
                const uint64_t aligned_col = (cur_col + align - 1ULL) & ~(align - 1ULL);
                if (aligned_col + pow2_elems > k_data) {
                    ++cur_row;
                    cur_col = pow2_elems;
                } else {
                    cur_col = aligned_col + pow2_elems;
                    if (cur_col == k_data) {
                        ++cur_row;
                        cur_col = 0ULL;
                    }
                }
            }
        }
        if (cur_col > 0ULL) ++cur_row;
        return (cur_row == 0ULL) ? 1ULL : cur_row;
    }

    // Verifier-side O(log N) indicator evaluation for a single packed table.
    ExtField eval_table_indicator(
        uint32_t table_id,
        std::span<const ExtField> r_dense,
        std::span<const ExtField> r_table) const {
        if (r_dense.size() != log2_dense_domain) {
            throw std::invalid_argument("JaggedPackPlan::eval_table_indicator: r_dense length mismatch");
        }
        const auto& sl = slice(table_id);
        if (r_table.size() != sl.log2_domain) {
            throw std::invalid_argument("JaggedPackPlan::eval_table_indicator: r_table length mismatch");
        }
        return eval_jagged_interval_eq(r_dense, sl.start_offset, sl.exact_elems, r_table);
    }

    // Verifier-side O(C * log N) batched indicator evaluation across multiple table claims.
    ExtField eval_batched_indicator(
        std::span<const ExtField> r_dense,
        std::span<const JaggedTableClaim> claims) const {
        if (r_dense.size() != log2_dense_domain) {
            throw std::invalid_argument("JaggedPackPlan::eval_batched_indicator: r_dense length mismatch");
        }
        ExtField acc = ExtField::zero();
        for (const auto& cl : claims) {
            const ExtField ind = eval_table_indicator(cl.table_id, r_dense, cl.r_table);
            acc += cl.batch_weight * ind;
        }
        return acc;
    }

    // Prover-side O(N) contiguous packing of heterogeneous Fp tables into m_rows_packed x k_data.
    std::vector<Fp> pack_tables_fp(std::span<const std::span<const Fp>> table_data) const {
        if (table_data.size() != slices.size()) {
            throw std::invalid_argument("JaggedPackPlan::pack_tables_fp: table count mismatch");
        }
        std::vector<Fp> packed(static_cast<size_t>(m_rows_packed * k_data), Fp::zero());
        for (size_t t = 0; t < slices.size(); ++t) {
            const auto& sl = slices[t];
            if (table_data[t].size() != static_cast<size_t>(sl.exact_elems)) {
                throw std::invalid_argument("JaggedPackPlan::pack_tables_fp: exact_elems mismatch for table " + sl.name);
            }
            std::memcpy(
                packed.data() + static_cast<size_t>(sl.start_offset),
                table_data[t].data(),
                static_cast<size_t>(sl.exact_elems) * sizeof(Fp));
        }
        return packed;
    }

    // Prover-side O(N) projection: constructs dense weight vector W[0 .. total_packed_elems)
    // such that sum_x D[x] * W[x] == sum_c batch_weight_c * f_{t_c}(r_{t_c}) with zero extra committed columns!
    std::vector<ExtField> build_jagged_dense_weights(std::span<const JaggedTableClaim> claims) const {
        std::vector<ExtField> w(static_cast<size_t>(total_packed_elems), ExtField::zero());
        for (const auto& cl : claims) {
            const auto& sl = slice(cl.table_id);
            if (cl.r_table.size() != sl.log2_domain) {
                throw std::invalid_argument("JaggedPackPlan::build_jagged_dense_weights: r_table length mismatch");
            }
            const auto eq_t = build_eq_prefix(cl.r_table, sl.exact_elems);
            for (uint64_t y = 0ULL; y < sl.exact_elems; ++y) {
                w[static_cast<size_t>(sl.start_offset + y)] += cl.batch_weight * eq_t[static_cast<size_t>(y)];
            }
        }
        return w;
    }

    // Prover-side O(L_t) direct table evaluation from packed Fp buffer (3 Fp muls/cell).
    ExtField eval_table_from_packed_fp(
        std::span<const Fp> packed_data,
        uint32_t table_id,
        std::span<const ExtField> r_table) const {
        if (packed_data.size() != static_cast<size_t>(m_rows_packed * k_data)) {
            throw std::invalid_argument("JaggedPackPlan::eval_table_from_packed_fp: packed_data size mismatch");
        }
        const auto& sl = slice(table_id);
        if (r_table.size() != sl.log2_domain) {
            throw std::invalid_argument("JaggedPackPlan::eval_table_from_packed_fp: r_table length mismatch");
        }
        const auto eq_t = build_eq_prefix(r_table, sl.exact_elems);
        ExtField acc = ExtField::zero();
        for (uint64_t y = 0ULL; y < sl.exact_elems; ++y) {
            const Fp val = packed_data[static_cast<size_t>(sl.start_offset + y)];
            if (!val.is_zero()) {
                acc += eq_t[static_cast<size_t>(y)] * val;
            }
        }
        return acc;
    }

    // Prover-side O(N) dense MLE evaluation at r_dense = (r_col || r_row) (LSB-first),
    // matching BAT-sigma rank-1 tensor product eq(r_row)^T * A_data * eq(r_col)!
    ExtField eval_dense_mle_fp(
        std::span<const Fp> packed_data,
        std::span<const ExtField> r_dense) const {
        if (packed_data.size() != static_cast<size_t>(m_rows_packed * k_data)) {
            throw std::invalid_argument("JaggedPackPlan::eval_dense_mle_fp: packed_data size mismatch");
        }
        if (r_dense.size() != log2_dense_domain) {
            throw std::invalid_argument("JaggedPackPlan::eval_dense_mle_fp: r_dense length mismatch");
        }
        const auto eq_col = build_eq_prefix(r_dense.subspan(0, log2_k_data), k_data);
        const auto eq_row = build_eq_prefix(r_dense.subspan(log2_k_data, log2_m_rows), m_rows_packed);
        ExtField total = ExtField::zero();
        for (uint64_t r = 0ULL; r < m_rows_packed; ++r) {
            ExtField row_dot = ExtField::zero();
            const Fp* row_ptr = packed_data.data() + static_cast<size_t>(r * k_data);
            for (uint64_t c = 0ULL; c < k_data; ++c) {
                if (!row_ptr[c].is_zero()) {
                    row_dot += eq_col[static_cast<size_t>(c)] * row_ptr[c];
                }
            }
            total += eq_row[static_cast<size_t>(r)] * row_dot;
        }
        return total;
    }

    // Canonical little-endian public layout serialization (Red-Line-1 invariance check & transcript binding).
    std::vector<uint8_t> serialize_public_layout() const {
        std::vector<uint8_t> out;
        auto push_u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFU));
        };
        auto push_u64 = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFULL));
        };
        push_u64(k_data);
        push_u64(total_packed_elems);
        push_u64(m_rows_packed);
        push_u64(m_rows_pow2);
        push_u32(log2_dense_domain);
        push_u32(static_cast<uint32_t>(slices.size()));
        for (const auto& sl : slices) {
            push_u32(sl.table_id);
            push_u32(static_cast<uint32_t>(sl.name.size()));
            out.insert(out.end(), sl.name.begin(), sl.name.end());
            push_u64(sl.exact_elems);
            push_u32(sl.log2_domain);
            push_u64(sl.start_offset);
            push_u64(sl.end_offset);
            push_u64(sl.row_start);
            push_u64(sl.col_start);
        }
        return out;
    }
};

// ============================================================================
// Public-Parameter-Only ARCHZKP-PROD-V2 Tree 1 & Static Vocab Jagged Builders
// ============================================================================
//
// Structurally enforces Red Line 1 by accepting ONLY public (TierConfig, TokenizerDims, SessionDims)
// and NEVER inspecting any private model weight, layer count, or drawer occupancy!

inline std::vector<JaggedTableSpec> build_public_jagged_tree1_specs(
    const TierConfig& t,
    const TokenizerDims& tok_dims,
    const SessionDims& sdims) {
    if (tok_dims.D != t.D) {
        throw std::invalid_argument("build_public_jagged_tree1_specs: tok_dims.D != tier.D");
    }
    const uint64_t D = t.D;
    const uint64_t D2 = D / 2ULL;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    const uint64_t K = sdims.K_pad;
    const uint64_t V_exact = tok_dims.V_tok;  // Public exact vocabulary size (eliminates V_tok -> V_pad waste!)

    std::vector<JaggedTableSpec> specs;
    specs.reserve(72);
    auto add = [&](std::string name, uint64_t exact_elems) {
        const uint32_t id = static_cast<uint32_t>(specs.size());
        specs.push_back(JaggedTableSpec::make(id, std::move(name), exact_elems));
    };

    // Step 1: Global Bus, EmbedPool & Output-Only K_pad Greedy (exact K_pad * V_tok!)
    add("o1/X", static_cast<uint64_t>(t.S_cap) * T * D);
    add("o1/wid_emb", static_cast<uint64_t>(t.B_emb_max) * T);
    add("o1/Y_emb", static_cast<uint64_t>(t.B_emb_max) * T * D);
    add("o1/Z_logit_k", K * V_exact);          // Exact K_pad * V_tok (saves 42.1% on Qwen3!)
    add("o1/z_star_k", K);

    // Step 2: LinearPool
    add("o1/Acc_lin", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/Res_lin", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/lin_q_s", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/lin_y_s", static_cast<uint64_t>(t.N_lin) * T * D);

    // Step 3A: RMSNorm
    add("o1/U_norm", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/U_eff", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/sigma_part", static_cast<uint64_t>(t.B_norm) * T);
    add("o1/r_slot", static_cast<uint64_t>(t.B_norm) * T);
    add("o1/Sigma_grp", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/b_odd", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/r_inv", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/norm_nm_s", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/norm_yn_s", static_cast<uint64_t>(t.B_norm) * T * D);

    // Step 3B: RoPE
    add("o1/U_rope", static_cast<uint64_t>(t.B_rope) * T * D);
    add("o1/rope_cr_hi", static_cast<uint64_t>(t.B_rope) * T * D2);
    add("o1/rope_sr_hi", static_cast<uint64_t>(t.B_rope) * T * D2);
    add("o1/rope_ye_s", static_cast<uint64_t>(t.B_rope) * T * D2);
    add("o1/rope_yo_s", static_cast<uint64_t>(t.B_rope) * T * D2);

    // Step 3C: SwiGLU
    add("o1/U_gate", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/V_up", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_x_hi", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_s_neg", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_s_pos", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_y_s", static_cast<uint64_t>(t.B_swiglu) * T * D);

    // Step 4: AttentionPool
    add("o1/Q_attn", static_cast<uint64_t>(t.B_attn) * T * D);
    add("o1/K_attn", static_cast<uint64_t>(t.B_attn) * T * D);
    add("o1/V_attn", static_cast<uint64_t>(t.B_attn) * T * D);
    add("o1/Acc_attn", static_cast<uint64_t>(t.B_attn) * T * D);
    add("o1/attn_qh_s", static_cast<uint64_t>(t.B_attn) * T * D);
    add("o1/attn_Mwin", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/attn_Sqk", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/attn_udiff", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/attn_bbig", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/attn_Etri", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/attn_Sqk_d", static_cast<uint64_t>(t.B_attn) * Th);
    add("o1/attn_bbig_d", static_cast<uint64_t>(t.B_attn) * Th);
    add("o1/attn_Ediag", static_cast<uint64_t>(t.B_attn) * Th);
    add("o1/attn_mmax", static_cast<uint64_t>(t.B_attn) * T);
    add("o1/attn_jpeak", static_cast<uint64_t>(t.B_attn) * T);
    add("o1/attn_Z", static_cast<uint64_t>(t.B_attn) * T);
    add("o1/attn_bpk_tri", static_cast<uint64_t>(t.B_attn) * T);
    add("o1/attn_apk", static_cast<uint64_t>(t.B_attn) * T);
    add("o1/attn_bpk", static_cast<uint64_t>(t.B_attn) * T);

    // Exact public Greedy delta_greedy low/high limbs (exact K_pad * V_tok!)
    add("o1/greedy_dg_l0", K * V_exact);
    add("o1/greedy_dg_l1", K * V_exact);

    // Pre-challenge LogUp-GKR / unified T_u16 + LogUp* multiplicities (II.4: m_u12 & m_u8 folded into m_u16!)
    add("o1/m_emb", static_cast<uint64_t>(t.R_cap) * D);
    add("o1/m_lin_src_x", static_cast<uint64_t>(t.S_cap));
    add("o1/m_lin_wid", static_cast<uint64_t>(t.R_cap));
    add("o1/m_lin_slot", static_cast<uint64_t>(t.N_lin));
    add("o1/m_norm_grp", static_cast<uint64_t>(t.G_norm));
    add("o1/m_attn_peak", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/m_bus_reads", static_cast<uint64_t>(t.S_cap));
    add("o1/m_u16_unified", T_U16_SIZE);
    add("o1/m_fn_logupstar", T_FN_TOTAL_SIZE);

    return specs;
}

inline std::vector<JaggedTableSpec> build_public_jagged_static_vocab_specs(
    const TierConfig& t,
    const TokenizerDims& tok_dims) {
    if (tok_dims.D != t.D) {
        throw std::invalid_argument("build_public_jagged_static_vocab_specs: tok_dims.D != tier.D");
    }
    std::vector<JaggedTableSpec> specs;
    specs.reserve(3);
    // Exact public vocab tables (eliminating V_tok -> V_pad = next_pow2(B_tok) * D waste)
    specs.push_back(JaggedTableSpec::make(0U, "static/E_tok", static_cast<uint64_t>(tok_dims.V_tok) * t.D));
    specs.push_back(JaggedTableSpec::make(1U, "static/valid_vocab", static_cast<uint64_t>(tok_dims.V_tok)));
    specs.push_back(JaggedTableSpec::make(2U, "static/is_eos", static_cast<uint64_t>(tok_dims.V_tok)));
    return specs;
}

}  // namespace archzkp
