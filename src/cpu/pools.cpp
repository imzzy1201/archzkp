#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp {

// ============================================================================
// 1. FlatSlicePlacement & FlatPackPlan
// ============================================================================

std::vector<ExtField> FlatSlicePlacement::extend_point(std::span<const ExtField> sub_pt) const {
    ARCHZKP_CHECK(sub_pt.size() == log2_elems);
    std::vector<ExtField> out;
    out.reserve(log2_chunk);
    out.insert(out.end(), sub_pt.begin(), sub_pt.end());
    const uint32_t extra = log2_chunk - log2_elems;
    for (uint32_t b = 0; b < extra; ++b) {
        out.push_back((((prefix_bits >> b) & 1ULL) != 0ULL) ? ExtField::one() : ExtField::zero());
    }
    return out;
}

FlatPackPlan FlatPackPlan::build(std::span<const FlatSliceSpec> specs, uint64_t max_chunk_elems) {
    ARCHZKP_CHECK(!specs.empty());
    ARCHZKP_CHECK(is_pow2_u64(max_chunk_elems));
    constexpr uint64_t kMaxDedicatedChunkElems = 1ULL << 46;

    std::vector<FlatSliceSpec> sorted(specs.begin(), specs.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
        ARCHZKP_CHECK(sorted[i].slice_id == i);
        ARCHZKP_CHECK(is_pow2_u64(sorted[i].num_elems));
        ARCHZKP_CHECK(sorted[i].num_elems <= kMaxDedicatedChunkElems);
    }

    // Sort descending by num_elems (tie-break by slice_id) so every placed offset is an exact multiple of num_elems.
    std::sort(sorted.begin(), sorted.end(), [](const FlatSliceSpec& a, const FlatSliceSpec& b) {
        if (a.num_elems != b.num_elems) return a.num_elems > b.num_elems;
        return a.slice_id < b.slice_id;
    });

    FlatPackPlan plan;
    plan.slices.resize(specs.size());

    for (const auto& sp : sorted) {
        uint32_t chosen = UINT32_MAX;
        if (sp.num_elems <= max_chunk_elems) {
            for (size_t c = 0; c < plan.chunk_used.size(); ++c) {
                if (plan.chunk_used[c] + sp.num_elems <= max_chunk_elems) {
                    chosen = static_cast<uint32_t>(c);
                    break;
                }
            }
        }
        if (chosen == UINT32_MAX) {
            chosen = static_cast<uint32_t>(plan.chunk_used.size());
            plan.chunk_used.push_back(0ULL);
        }

        const uint64_t off = plan.chunk_used[chosen];
        ARCHZKP_CHECK((off & (sp.num_elems - 1ULL)) == 0ULL);
        plan.chunk_used[chosen] += sp.num_elems;

        FlatSlicePlacement pl;
        pl.slice_id = sp.slice_id;
        pl.chunk_idx = chosen;
        pl.offset = off;
        pl.num_elems = sp.num_elems;
        pl.log2_elems = log2_exact_u64(sp.num_elems);
        pl.prefix_bits = off >> pl.log2_elems;
        plan.slices[sp.slice_id] = pl;
    }

    plan.chunk_lens.resize(plan.chunk_used.size());
    for (size_t c = 0; c < plan.chunk_used.size(); ++c) {
        plan.chunk_lens[c] = next_pow2_u64(plan.chunk_used[c]);
        ARCHZKP_CHECK(plan.chunk_lens[c] <= kMaxDedicatedChunkElems);
    }
    for (auto& pl : plan.slices) {
        pl.log2_chunk = log2_exact_u64(plan.chunk_lens[pl.chunk_idx]);
    }
    return plan;
}

namespace {

// ============================================================================
// 2. General Helpers (Horner, Bit-Complement, EQ-Tables, Mask Counting)
// ============================================================================

inline constexpr uint64_t kShift16 = 1ULL << 16;
inline constexpr uint64_t kShift23 = 1ULL << 23;
inline constexpr uint64_t kShift24 = 1ULL << 24;
inline constexpr uint64_t kShift32 = 1ULL << 32;
inline constexpr uint64_t kShift47 = 1ULL << 47;

template <size_t N>
inline ExtField horner_batch_ext(const std::array<ExtField, N>& rels, ExtField eta) noexcept {
    ExtField acc = rels[N - 1];
    for (int i = static_cast<int>(N) - 2; i >= 0; --i) {
        acc = acc * eta + rels[static_cast<size_t>(i)];
    }
    return acc;
}

inline std::vector<ExtField> complement_point(std::span<const ExtField> pt) {
    std::vector<ExtField> out(pt.size());
    const ExtField one = ExtField::one();
    for (size_t i = 0; i < pt.size(); ++i) {
        out[i] = one - pt[i];
    }
    return out;
}

inline std::vector<ExtField> build_eq_table_local(std::span<const ExtField> pt) {
    // LSB-first: pt[0] is bit 0 (lowest bit), pt.back() is the MSB.
    std::vector<ExtField> eq = {ExtField::one()};
    const ExtField one = ExtField::one();
    for (const ExtField& r : pt) {
        const ExtField om = one - r;
        const size_t half = eq.size();
        std::vector<ExtField> next(half * 2ULL);
        for (size_t i = 0; i < half; ++i) {
            next[i] = eq[i] * om;
            next[i + half] = eq[i] * r;
        }
        eq = std::move(next);
    }
    return eq;
}

// Closed-form O(log T) MLE of triangle indicator I_le(a, b) = 1[b <= a] on (T/2, T).
inline ExtField eval_i_le_mle(std::span<const ExtField> r_a, std::span<const ExtField> r_b) {
    ARCHZKP_CHECK(r_b.size() == r_a.size() + 1U);
    const ExtField b_hi = r_b.back();
    const std::span<const ExtField> b_lo(r_b.data(), r_a.size());
    return (ExtField::one() - b_hi) * causal_ge_mle(r_a, b_lo);
}

inline uint64_t zc_mask_slots(const OnlineZcShapeMeta& m) noexcept {
    const uint64_t u_cnt = static_cast<uint64_t>(m.num_vars) * static_cast<uint64_t>(m.degree) +
                           static_cast<uint64_t>(m.priv_degree) + 1ULL;
    const uint64_t end_cnt = (m.priv_degree > 0U) ? static_cast<uint64_t>(m.num_end_values) : 0ULL;
    return u_cnt + end_cnt;
}

inline uint64_t logup_mask_slots(const OnlineLogUpShapeMeta& m) noexcept {
    const uint64_t K = static_cast<uint64_t>(m.query_log2_sizes.size());
    // 7*K for root_zero + root_merge + 8 for H-1(b) pre-beta degree-3 root_nonzero_gate (1 s_rm + 4 U + 3 end)
    uint64_t total = 7ULL * K + 8ULL;
    for (uint32_t L : m.query_log2_sizes) {
        total += static_cast<uint64_t>(L) * static_cast<uint64_t>(L) + 6ULL * static_cast<uint64_t>(L);
    }
    const uint64_t Lt = static_cast<uint64_t>(m.table_log2_size);
    total += Lt * Lt + 6ULL * Lt;
    return total;
}

inline bool ct_digest_eq_local(const Digest256& a, const Digest256& b) noexcept {
    uint8_t diff = 0U;
    for (size_t i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0U;
}

inline Seed256 derive_online_tree_seed(const Seed256& base, std::string_view tag) {
    Blake2bState st;
    st.init(32);
    st.update(base);
    st.update_u64_le(tag.size());
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tag.data()), tag.size()));
    return st.finalize_256();
}

// 64-bit-safe power-of-2 chunk shape (avoids 32-bit shift/cast overflow for len in [2^31 .. 2^46])
inline std::vector<uint32_t> flat_chunk_shape(uint64_t len) {
    ARCHZKP_CHECK(len > 0ULL && is_pow2_u64(len));
    const uint32_t k = log2_exact_u64(len);
    ARCHZKP_CHECK(k <= 46U);
    if (k <= 30U) {
        return {1U << k};
    }
    return {1U << 23U, 1U << (k - 23U)};
}

inline uint64_t choose_tree1_k_data(uint64_t total_elems) noexcept {
    if (total_elems <= (1ULL << 20)) return 1ULL << 14;
    if (total_elems <= (1ULL << 24)) return 1ULL << 18;
    if (total_elems <= (1ULL << 27)) return 1ULL << 20;
    if (total_elems <= (1ULL << 29)) return 1ULL << 22;
    if (total_elems <= (1ULL << 31)) return 1ULL << 23;
    if (total_elems <= (1ULL << 33)) return 1ULL << 25;
    if (total_elems <= (1ULL << 35)) return 1ULL << 26;
    return 1ULL << 27;
}

inline uint64_t choose_tree2_k_data(uint64_t total_elems) noexcept {
    if (total_elems <= (1ULL << 18)) return 1ULL << 14;
    if (total_elems <= (1ULL << 22)) return 1ULL << 18;
    if (total_elems <= (1ULL << 26)) return 1ULL << 21;
    if (total_elems <= (1ULL << 30)) return 1ULL << 23;
    if (total_elems <= (1ULL << 32)) return 1ULL << 25;
    return 1ULL << 26;
}

inline uint64_t choose_tree3_k_data(uint64_t total_elems) noexcept {
    uint64_t k = next_pow2_u64((total_elems + 3ULL) / 4ULL);
    if (k < (1ULL << 12)) k = 1ULL << 12;
    if (k > (1ULL << 20)) k = 1ULL << 20;
    return k;
}

// Extract a slice [offset .. offset + len) directly from a committed Fp JointMasterTree
// without copying the whole packed table (reads compact data_fp_ of shape m_rows x k_data,
// which is always populated even for 1B/8B streaming trees where coeffs_fp_ is omitted).
std::vector<Fp> extract_t1_slice_fp(const JointMasterTree& t1,
                                    uint32_t table_id,
                                    uint64_t offset,
                                    uint64_t len) {
    const auto& lay = t1.layout();
    ARCHZKP_CHECK(!lay.is_ext && table_id < lay.tables.size());
    const auto& ent = lay.tables[table_id];
    ARCHZKP_CHECK(offset + len <= ent.num_elems);

    const auto data = t1.data_fp();
    ARCHZKP_CHECK(lay.m_rows > 0 && data.size() == static_cast<size_t>(lay.m_rows * lay.k_data));
    const uint64_t stride = lay.k_data;

    std::vector<Fp> out(static_cast<size_t>(len));
    if (ent.num_elems <= lay.k_data) {
        const size_t base = static_cast<size_t>(ent.row_start * stride + ent.col_start + offset);
        std::memcpy(out.data(), data.data() + base, static_cast<size_t>(len) * sizeof(Fp));
    } else {
        uint64_t done = 0ULL;
        while (done < len) {
            const uint64_t pos = offset + done;
            const uint64_t r_off = pos / lay.k_data;
            const uint64_t c_off = pos % lay.k_data;
            const uint64_t take = std::min(len - done, lay.k_data - c_off);
            const size_t src = static_cast<size_t>((ent.row_start + r_off) * stride + c_off);
            std::memcpy(out.data() + done, data.data() + src, static_cast<size_t>(take) * sizeof(Fp));
            done += take;
        }
    }
    return out;
}

std::vector<ExtField> extract_t1_slice_ext(const JointMasterTree& t1,
                                           uint32_t table_id,
                                           uint64_t offset,
                                           uint64_t len) {
    const auto fp_v = extract_t1_slice_fp(t1, table_id, offset, len);
    std::vector<ExtField> out(fp_v.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (fp_v.size() >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(fp_v.size()); ++i) {
        out[static_cast<size_t>(i)] = ExtField(fp_v[static_cast<size_t>(i)]);
    }
    return out;
}

inline PcsColRef mk_ref(std::string lbl,
                        uint32_t tree_idx,
                        uint32_t table_id,
                        std::vector<uint32_t> full_shape,
                        std::vector<uint32_t> kept_axes = {},
                        bool is_ext = false) {
    PcsColRef r;
    r.label = std::move(lbl);
    r.tree_idx = tree_idx;
    r.table_id = table_id;
    r.full_shape = std::move(full_shape);
    r.kept_axes = std::move(kept_axes);
    r.is_ext = is_ext;
    r.is_virtual = false;
    return r;
}

inline PcsColRef mk_virt_ref(std::string lbl,
                             std::vector<uint32_t> full_shape,
                             std::vector<uint32_t> kept_axes = {}) {
    PcsColRef r;
    r.label = std::move(lbl);
    r.full_shape = std::move(full_shape);
    r.kept_axes = std::move(kept_axes);
    r.is_ext = true;
    r.is_virtual = true;
    return r;
}

// ============================================================================
// 3. CPU / CUDA Folding & Witness Split Helpers
// ============================================================================

std::vector<ExtField> fold_w_packed_1axis(const StaticModelBundle& model,
                                          std::span<const ExtField> alpha_c,
                                          bool prefer_cuda) {
    const uint32_t R = model.tier.R_cap;
    const uint32_t D = model.tier.D;
    const auto eq_c = build_eq_table_local(alpha_c);
    std::vector<ExtField> out(static_cast<size_t>(R) * D, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && static_cast<uint64_t>(R) * D >= 4096ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_w_packed_1axis(model.W_packed, R, D, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (R >= 64U)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(R); ++r) {
        const uint8_t* w_r = model.W_packed.data() + static_cast<size_t>(r) * D * D * 3ULL;
        ExtField* out_r = out.data() + static_cast<size_t>(r) * D;
        for (uint32_t k = 0; k < D; ++k) {
            const uint8_t* w_rk = w_r + static_cast<size_t>(k) * D * 3ULL;
            ExtField acc = ExtField::zero();
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t wv = unpack_i24_3bytes(w_rk + static_cast<size_t>(c) * 3ULL);
                if (wv != 0) {
                    acc += eq_c[c] * Fp::from_signed(wv);
                }
            }
            out_r[k] = acc;
        }
    }
    return out;
}

std::vector<ExtField> fold_w_packed_2axis(const StaticModelBundle& model,
                                          std::span<const ExtField> alpha_k,
                                          std::span<const ExtField> alpha_c,
                                          bool prefer_cuda) {
    const uint32_t R = model.tier.R_cap;
    const uint32_t D = model.tier.D;
    const auto eq_k = build_eq_table_local(alpha_k);
    const auto eq_c = build_eq_table_local(alpha_c);
    std::vector<ExtField> out(R, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && static_cast<uint64_t>(R) * D >= 4096ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_w_packed_2axis(model.W_packed, R, D, eq_k, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (R >= 64U)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(R); ++r) {
        const uint8_t* w_r = model.W_packed.data() + static_cast<size_t>(r) * D * D * 3ULL;
        ExtField acc_r = ExtField::zero();
        for (uint32_t k = 0; k < D; ++k) {
            const uint8_t* w_rk = w_r + static_cast<size_t>(k) * D * 3ULL;
            ExtField acc_k = ExtField::zero();
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t wv = unpack_i24_3bytes(w_rk + static_cast<size_t>(c) * 3ULL);
                if (wv != 0) {
                    acc_k += eq_c[c] * Fp::from_signed(wv);
                }
            }
            acc_r += eq_k[k] * acc_k;
        }
        out[static_cast<size_t>(r)] = acc_r;
    }
    return out;
}

std::vector<ExtField> fold_i32_bc(std::span<const int32_t> src,
                                  uint32_t A,
                                  uint32_t B,
                                  uint32_t C,
                                  std::span<const ExtField> eq_b,
                                  std::span<const ExtField> eq_c,
                                  bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(A, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_i32_bc(src, A, B, C, eq_b, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (A >= 32U)
#endif
    for (int64_t a = 0; a < static_cast<int64_t>(A); ++a) {
        const int32_t* p_a = src.data() + static_cast<size_t>(a) * B * C;
        ExtField acc_a = ExtField::zero();
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t* p_ab = p_a + static_cast<size_t>(b) * C;
            ExtField acc_b = ExtField::zero();
            for (uint32_t c = 0; c < C; ++c) {
                const int32_t v = p_ab[c];
                if (v != 0) acc_b += eq_c[c] * Fp::from_signed(v);
            }
            acc_a += eq_b[b] * acc_b;
        }
        out[static_cast<size_t>(a)] = acc_a;
    }
    return out;
}

std::vector<ExtField> fold_i64_bc(std::span<const int64_t> src,
                                  uint32_t A,
                                  uint32_t B,
                                  uint32_t C,
                                  std::span<const ExtField> eq_b,
                                  std::span<const ExtField> eq_c,
                                  bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(A, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_i64_bc(src, A, B, C, eq_b, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (A >= 32U)
#endif
    for (int64_t a = 0; a < static_cast<int64_t>(A); ++a) {
        const int64_t* p_a = src.data() + static_cast<size_t>(a) * B * C;
        ExtField acc_a = ExtField::zero();
        for (uint32_t b = 0; b < B; ++b) {
            const int64_t* p_ab = p_a + static_cast<size_t>(b) * C;
            ExtField acc_b = ExtField::zero();
            for (uint32_t c = 0; c < C; ++c) {
                const int64_t v = p_ab[c];
                if (v != 0) acc_b += eq_c[c] * Fp::from_signed(v);
            }
            acc_a += eq_b[b] * acc_b;
        }
        out[static_cast<size_t>(a)] = acc_a;
    }
    return out;
}

std::vector<ExtField> fold_i32_b(std::span<const int32_t> src,
                                 uint32_t A,
                                 uint32_t B,
                                 uint32_t C,
                                 std::span<const ExtField> eq_b,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(static_cast<size_t>(A) * C, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_i32_b(src, A, B, C, eq_b, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (A >= 32U)
#endif
    for (int64_t a = 0; a < static_cast<int64_t>(A); ++a) {
        const int32_t* p_a = src.data() + static_cast<size_t>(a) * B * C;
        ExtField* out_a = out.data() + static_cast<size_t>(a) * C;
        for (uint32_t b = 0; b < B; ++b) {
            const ExtField wb = eq_b[b];
            const int32_t* p_ab = p_a + static_cast<size_t>(b) * C;
            for (uint32_t c = 0; c < C; ++c) {
                const int32_t v = p_ab[c];
                if (v != 0) out_a[c] += wb * Fp::from_signed(v);
            }
        }
    }
    return out;
}

std::vector<ExtField> fold_i32_c(std::span<const int32_t> src,
                                 uint32_t A,
                                 uint32_t B,
                                 uint32_t C,
                                 std::span<const ExtField> eq_c,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(static_cast<size_t>(A) * B, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_i32_c(src, A, B, C, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(A) * B >= 128ULL)
#endif
    for (int64_t ab = 0; ab < static_cast<int64_t>(static_cast<size_t>(A) * B); ++ab) {
        const int32_t* p = src.data() + static_cast<size_t>(ab) * C;
        ExtField acc = ExtField::zero();
        for (uint32_t c = 0; c < C; ++c) {
            const int32_t v = p[c];
            if (v != 0) acc += eq_c[c] * Fp::from_signed(v);
        }
        out[static_cast<size_t>(ab)] = acc;
    }
    return out;
}

std::vector<ExtField> fold_i64_c(std::span<const int64_t> src,
                                 uint32_t A,
                                 uint32_t B,
                                 uint32_t C,
                                 std::span<const ExtField> eq_c) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(static_cast<size_t>(A) * B, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(A) * B >= 128ULL)
#endif
    for (int64_t ab = 0; ab < static_cast<int64_t>(static_cast<size_t>(A) * B); ++ab) {
        const int64_t* p = src.data() + static_cast<size_t>(ab) * C;
        ExtField acc = ExtField::zero();
        for (uint32_t c = 0; c < C; ++c) {
            const int64_t v = p[c];
            if (v != 0) acc += eq_c[c] * Fp::from_signed(v);
        }
        out[static_cast<size_t>(ab)] = acc;
    }
    return out;
}

std::vector<ExtField> fold_u64_b(std::span<const uint64_t> src,
                                 uint32_t A,
                                 uint32_t B,
                                 std::span<const ExtField> eq_b) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B);
    std::vector<ExtField> out(A, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (A >= 64U)
#endif
    for (int64_t a = 0; a < static_cast<int64_t>(A); ++a) {
        const uint64_t* p = src.data() + static_cast<size_t>(a) * B;
        ExtField acc = ExtField::zero();
        for (uint32_t b = 0; b < B; ++b) {
            if (p[b] != 0ULL) acc += eq_b[b] * Fp(p[b]);
        }
        out[static_cast<size_t>(a)] = acc;
    }
    return out;
}

std::vector<ExtField> fold_ext_b(std::span<const ExtField> src,
                                 uint32_t A,
                                 uint32_t B,
                                 std::span<const ExtField> eq_b,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B);
    std::vector<ExtField> out(A, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available()) {
        cuda::cuda_auth_fold_ext_b(src, A, B, eq_b, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (A >= 64U)
#endif
    for (int64_t a = 0; a < static_cast<int64_t>(A); ++a) {
        const ExtField* p = src.data() + static_cast<size_t>(a) * B;
        ExtField acc = ExtField::zero();
        for (uint32_t b = 0; b < B; ++b) {
            acc += eq_b[b] * p[b];
        }
        out[static_cast<size_t>(a)] = acc;
    }
    return out;
}

// Compute exact SatRoundShift12 witness limbs for a single int64_t accumulator.
// Guarantees: acc + 2048 == 4096 * (y + (1 - 2*s)*d) + r, y = y_lo + 65536*y_hi - 2^23.
inline void sat_round_shift12_elem(int64_t acc,
                                   Fp& y_lo,
                                   Fp& y_hi,
                                   Fp& r_out,
                                   Fp& s_out,
                                   Fp& d0,
                                   Fp& d1,
                                   Fp& d2) noexcept {
    // Exact Euclidean floor division (acc + 2048) = 4096 * q_raw + r, r in [0, 4095]
    const int64_t num = acc + Q12_HALF;
    const int64_t q_raw = num >> Q12_SHIFT;  // Arithmetic shift == floor division for two's complement
    const uint64_t rem = static_cast<uint64_t>(num - (q_raw << Q12_SHIFT));

    int64_t y = q_raw;
    uint64_t s = 0ULL;
    uint64_t d = 0ULL;
    if (q_raw > INT24_MAX) {
        y = INT24_MAX;
        s = 0ULL;
        d = static_cast<uint64_t>(q_raw - INT24_MAX);
    } else if (q_raw < INT24_MIN) {
        y = INT24_MIN;
        s = 1ULL;
        d = static_cast<uint64_t>(INT24_MIN - q_raw);
    }
    const uint64_t y_u24 = static_cast<uint64_t>(y + INT24_MAX + 1LL);  // y + 2^23 in [0, 2^24 - 1]
    y_lo = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    y_hi = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
    r_out = Fp::from_raw_unchecked(rem);
    s_out = Fp::from_raw_unchecked(s);
    d0 = Fp::from_raw_unchecked(d & 0xFFFFULL);
    d1 = Fp::from_raw_unchecked((d >> 16) & 0xFFFFULL);
    d2 = Fp::from_raw_unchecked((d >> 32) & 0xFFFFULL);
}

// Compute exact ClampInt24 witness limbs for Z in [-3*2^23, 3*2^23].
inline void clamp_int24_elem(int64_t z,
                             Fp& y_lo,
                             Fp& y_hi,
                             Fp& s_out,
                             Fp& d0,
                             Fp& d1) noexcept {
    int64_t y = z;
    uint64_t s = 0ULL;
    uint64_t d = 0ULL;
    if (z > INT24_MAX) {
        y = INT24_MAX;
        s = 0ULL;
        d = static_cast<uint64_t>(z - INT24_MAX);
    } else if (z < INT24_MIN) {
        y = INT24_MIN;
        s = 1ULL;
        d = static_cast<uint64_t>(INT24_MIN - z);
    }
    const uint64_t y_u24 = static_cast<uint64_t>(y + INT24_MAX + 1LL);
    y_lo = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    y_hi = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
    s_out = Fp::from_raw_unchecked(s);
    d0 = Fp::from_raw_unchecked(d & 0xFFFFULL);
    d1 = Fp::from_raw_unchecked((d >> 16) & 0xFFFFULL);
}

void accumulate_hist_fp(std::span<const Fp> values,
                        uint32_t num_bins,
                        std::span<uint64_t> counts,
                        bool prefer_cuda) {
    ARCHZKP_CHECK(counts.size() == num_bins);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && values.size() >= 65536ULL && is_cuda_available()) {
        cuda::cuda_accumulate_histogram_fp(values, num_bins, counts);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    for (const Fp& x : values) {
        if (x.v >= num_bins) {
            throw std::runtime_error("Range/LUT witness value exceeds table domain in accumulate_hist_fp");
        }
        counts[static_cast<size_t>(x.v)] += 1ULL;
    }
}

// ============================================================================
// 4. OnlinePoolPlan Table Registrations & Symbolic Shape Metadata
// ============================================================================

std::vector<FlatSliceSpec> build_u16_slice_specs(const TierConfig& t,
                                                 const TokenizerDims& tok_dims,
                                                 const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    const uint64_t kv = static_cast<uint64_t>(sdims.K_pad) * tok_dims.V_pad;
    const uint64_t lin = static_cast<uint64_t>(t.N_lin) * T * D;
    const uint64_t n3 = static_cast<uint64_t>(t.B_norm) * T * D;
    const uint64_t g2 = static_cast<uint64_t>(t.G_norm) * T;
    const uint64_t r3 = static_cast<uint64_t>(t.B_rope) * T * D;
    const uint64_t rh = static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL);
    const uint64_t sw = static_cast<uint64_t>(t.B_swiglu) * T * D;
    const uint64_t a3 = static_cast<uint64_t>(t.B_attn) * T * D;
    const uint64_t atri = static_cast<uint64_t>(t.B_attn) * Th * T;
    const uint64_t adiag = static_cast<uint64_t>(t.B_attn) * Th;
    const uint64_t arow = static_cast<uint64_t>(t.B_attn) * T;

    std::vector<FlatSliceSpec> s(NUM_U16_SLICES);
    auto set = [&](U16SliceId id, uint64_t n) { s[id] = FlatSliceSpec{static_cast<uint32_t>(id), n}; };

    set(U16_GREEDY_DG_L0, kv);
    set(U16_LIN_Q_YLO, lin);
    set(U16_LIN_Q_D0, lin);
    set(U16_LIN_Q_D1, lin);
    set(U16_LIN_Q_D2, lin);
    set(U16_LIN_Y_LO, lin);
    set(U16_LIN_Y_D0, lin);
    set(U16_LIN_Y_D1, lin);

    set(U16_NORM_NM_YLO, n3);
    set(U16_NORM_NM_D0, n3);
    set(U16_NORM_NM_D1, n3);
    set(U16_NORM_NM_D2, n3);
    set(U16_NORM_YN_YLO, n3);
    set(U16_NORM_YN_D0, n3);
    set(U16_NORM_YN_D1, n3);

    for (uint32_t id = U16_NORM_SG_L0; id <= U16_NORM_GI_L1; ++id) {
        set(static_cast<U16SliceId>(id), g2);
    }

    set(U16_ROPE_Y_LO, r3);
    for (uint32_t id = U16_ROPE_QROT_LO; id <= U16_ROPE_YO_D1; ++id) {
        set(static_cast<U16SliceId>(id), rh);
    }

    for (uint32_t id = U16_SWI_X_LO; id <= U16_SWI_D1; ++id) {
        set(static_cast<U16SliceId>(id), sw);
    }

    for (uint32_t id = U16_ATTN_QH_YLO; id <= U16_ATTN_RG_L1; ++id) {
        set(static_cast<U16SliceId>(id), a3);
    }
    for (uint32_t id = U16_ATTN_DIN_L0; id <= U16_ATTN_DBIG_L2; ++id) {
        set(static_cast<U16SliceId>(id), atri);
    }
    for (uint32_t id = U16_ATTN_SQKD_L0; id <= U16_ATTN_DBIGD_L2; ++id) {
        set(static_cast<U16SliceId>(id), adiag);
    }
    set(U16_ATTN_DPK_L0, arow);
    return s;
}

std::vector<FlatSliceSpec> build_u12_slice_specs(const TierConfig& t, const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    std::vector<FlatSliceSpec> s(NUM_U12_SLICES);
    auto set = [&](U12SliceId id, uint64_t n) { s[id] = FlatSliceSpec{static_cast<uint32_t>(id), n}; };

    set(U12_LIN_Q_R, static_cast<uint64_t>(t.N_lin) * T * D);
    set(U12_NORM_NM_R, static_cast<uint64_t>(t.B_norm) * T * D);
    set(U12_NORM_YN_R, static_cast<uint64_t>(t.B_norm) * T * D);
    set(U12_ROPE_R_CROT, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(U12_ROPE_R_SROT, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(U12_ROPE_R_YE, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(U12_ROPE_R_YO, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(U12_SWI_R, static_cast<uint64_t>(t.B_swiglu) * T * D);
    set(U12_ATTN_QH_R, static_cast<uint64_t>(t.B_attn) * T * D);
    set(U12_ATTN_R_QK, static_cast<uint64_t>(t.B_attn) * Th * T);
    set(U12_ATTN_R_QK_DIAG, static_cast<uint64_t>(t.B_attn) * Th);
    return s;
}

std::vector<FlatSliceSpec> build_u8_slice_specs(const TierConfig& t,
                                                const TokenizerDims& tok_dims,
                                                const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    std::vector<FlatSliceSpec> s(NUM_U8_SLICES);
    auto set = [&](U8SliceId id, uint64_t n) { s[id] = FlatSliceSpec{static_cast<uint32_t>(id), n}; };

    set(U8_GREEDY_DG_L1, static_cast<uint64_t>(sdims.K_pad) * tok_dims.V_pad);
    set(U8_LIN_Q_YHI, static_cast<uint64_t>(t.N_lin) * T * D);
    set(U8_LIN_Y_HI, static_cast<uint64_t>(t.N_lin) * T * D);
    set(U8_NORM_NM_YHI, static_cast<uint64_t>(t.B_norm) * T * D);
    set(U8_NORM_YN_YHI, static_cast<uint64_t>(t.B_norm) * T * D);
    set(U8_ROPE_Y_HI, static_cast<uint64_t>(t.B_rope) * T * D);
    set(U8_ROPE_QROT_HI, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(U8_SWI_YHI, static_cast<uint64_t>(t.B_swiglu) * T * D);
    set(U8_SWI_D2, static_cast<uint64_t>(t.B_swiglu) * T * D);
    set(U8_ATTN_QH_YHI, static_cast<uint64_t>(t.B_attn) * T * D);
    set(U8_ATTN_OA_YHI, static_cast<uint64_t>(t.B_attn) * T * D);
    set(U8_ATTN_RA_L2, static_cast<uint64_t>(t.B_attn) * T * D);
    set(U8_ATTN_RG_L2, static_cast<uint64_t>(t.B_attn) * T * D);
    set(U8_ATTN_DIN_L1, static_cast<uint64_t>(t.B_attn) * Th * T);
    set(U8_ATTN_DOUT_L1, static_cast<uint64_t>(t.B_attn) * Th * T);
    set(U8_ATTN_DPK_L1, static_cast<uint64_t>(t.B_attn) * T);
    return s;
}

std::vector<FlatSliceSpec> build_fn_slice_specs(const TierConfig& t, const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    std::vector<FlatSliceSpec> s(NUM_FN_SLICES);
    auto set = [&](FnSliceId id, uint64_t n) { s[id] = FlatSliceSpec{static_cast<uint32_t>(id), n}; };

    set(FN_SWI_SILU, static_cast<uint64_t>(t.B_swiglu) * T * D);
    set(FN_ROPE_COS, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(FN_ROPE_SIN, static_cast<uint64_t>(t.B_rope) * T * (D / 2ULL));
    set(FN_ATTN_EXP_TRI, static_cast<uint64_t>(t.B_attn) * Th * T);
    set(FN_ATTN_EXP_DIAG, static_cast<uint64_t>(t.B_attn) * Th);
    return s;
}

std::vector<TableRegistration> build_tree1_regs(const TierConfig& t,
                                                const TokenizerDims& tok_dims,
                                                const SessionDims& sdims,
                                                const OnlinePoolPlan& plan) {
    const uint32_t D = t.D;
    const uint32_t T = sdims.T;
    const uint32_t Th = T / 2U;

    std::vector<TableRegistration> regs;
    regs.reserve(plan.t1_total_tables);
    auto add = [&](std::string name, std::vector<uint32_t> shp) {
        regs.push_back(TableRegistration::make(std::move(name), std::move(shp)));
    };

    // 0..4: Step 1
    add("o1/X", {t.S_cap, T, D});
    add("o1/wid_emb", {t.B_emb_max, T});
    add("o1/Y_emb", {t.B_emb_max, T, D});
    add("o1/Z_logit_k", {sdims.K_pad, tok_dims.V_pad});
    add("o1/z_star_k", {sdims.K_pad});

    // 5..8: Step 2
    add("o1/Acc_lin", {t.N_lin, T, D});
    add("o1/Res_lin", {t.N_lin, T, D});
    add("o1/lin_q_s", {t.N_lin, T, D});
    add("o1/lin_y_s", {t.N_lin, T, D});

    // 9..17: Step 3A
    add("o1/U_norm", {t.B_norm, T, D});
    add("o1/U_eff", {t.B_norm, T, D});
    add("o1/sigma_part", {t.B_norm, T});
    add("o1/r_slot", {t.B_norm, T});
    add("o1/Sigma_grp", {t.G_norm, T});
    add("o1/b_odd", {t.G_norm, T});
    add("o1/r_inv", {t.G_norm, T});
    add("o1/norm_nm_s", {t.B_norm, T, D});
    add("o1/norm_yn_s", {t.B_norm, T, D});

    // 18..22: Step 3B
    add("o1/U_rope", {t.B_rope, T, D});
    add("o1/rope_cr_hi", {t.B_rope, T, D / 2U});
    add("o1/rope_sr_hi", {t.B_rope, T, D / 2U});
    add("o1/rope_ye_s", {t.B_rope, T, D / 2U});
    add("o1/rope_yo_s", {t.B_rope, T, D / 2U});

    // 23..28: Step 3C
    add("o1/U_gate", {t.B_swiglu, T, D});
    add("o1/V_up", {t.B_swiglu, T, D});
    add("o1/swi_x_hi", {t.B_swiglu, T, D});
    add("o1/swi_s_neg", {t.B_swiglu, T, D});
    add("o1/swi_s_pos", {t.B_swiglu, T, D});
    add("o1/swi_y_s", {t.B_swiglu, T, D});

    // 29..47: Step 4
    add("o1/Q_attn", {t.B_attn, T, D});
    add("o1/K_attn", {t.B_attn, T, D});
    add("o1/V_attn", {t.B_attn, T, D});
    add("o1/Acc_attn", {t.B_attn, T, D});
    add("o1/attn_qh_s", {t.B_attn, T, D});
    add("o1/attn_Mwin", {t.B_attn, Th, T});
    add("o1/attn_Sqk", {t.B_attn, Th, T});
    add("o1/attn_udiff", {t.B_attn, Th, T});
    add("o1/attn_bbig", {t.B_attn, Th, T});
    add("o1/attn_Etri", {t.B_attn, Th, T});
    add("o1/attn_Sqk_d", {t.B_attn, Th});
    add("o1/attn_bbig_d", {t.B_attn, Th});
    add("o1/attn_Ediag", {t.B_attn, Th});
    add("o1/attn_mmax", {t.B_attn, T});
    add("o1/attn_jpeak", {t.B_attn, T});
    add("o1/attn_Z", {t.B_attn, T});
    add("o1/attn_bpk_tri", {t.B_attn, T});
    add("o1/attn_apk", {t.B_attn, T});
    add("o1/attn_bpk", {t.B_attn, T});

    // 48..58: Multiplicities
    add("o1/m_emb", {t.R_cap, D});
    add("o1/m_lin_src_x", {t.S_cap});
    add("o1/m_lin_wid", {t.R_cap});
    add("o1/m_lin_slot", {t.N_lin});
    add("o1/m_norm_grp", {t.G_norm});
    add("o1/m_attn_peak", {t.B_attn, Th, T});
    add("o1/m_bus_reads", {t.S_cap});
    add("o1/m_u16", {T_U16_SIZE});
    add("o1/m_u12", {T_U12_SIZE});
    add("o1/m_u8", {256U});
    add("o1/m_fn", {T_FN_TOTAL_SIZE});

    ARCHZKP_CHECK(regs.size() == T1_NUM_DIRECT_TABLES);

    // Packed range & LUT chunks (64-bit-safe multi-axis shapes for chunks >= 2^31)
    for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
        add("o1/u16_c" + std::to_string(c), flat_chunk_shape(plan.u16_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
        add("o1/u12_c" + std::to_string(c), flat_chunk_shape(plan.u12_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
        add("o1/u8_c" + std::to_string(c), flat_chunk_shape(plan.u8_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.fn_plan.num_chunks(); ++c) {
        add("o1/fn_idx_c" + std::to_string(c), flat_chunk_shape(plan.fn_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.fn_plan.num_chunks(); ++c) {
        add("o1/fn_val_c" + std::to_string(c), flat_chunk_shape(plan.fn_plan.chunk_lens[c]));
    }

    ARCHZKP_CHECK(regs.size() == plan.t1_total_tables);
    return regs;
}

std::vector<TableRegistration> build_tree2_regs(const TierConfig& t, const SessionDims& sdims) {
    const uint32_t D = t.D;
    const uint32_t T = sdims.T;
    std::vector<TableRegistration> regs;
    regs.reserve(NUM_TREE2_TABLES);
    auto add = [&](const char* name, std::vector<uint32_t> shp) {
        regs.push_back(TableRegistration::make(name, std::move(shp)));
    };

    add("o2/w_star_emb", {t.R_cap, D});
    add("o2/y_star_emb", {t.B_emb_max, T});
    add("o2/z_logit_k_fold", {sdims.K_pad});
    add("o2/x_logit_t_fold", {T});
    add("o2/a_acc", {t.N_lin});
    add("o2/u_bar", {t.I_mm, D});
    add("o2/w_bar", {t.I_mm, D});
    add("o2/p_mm", {t.I_mm});
    add("o2/g_slot", {t.I_mm});
    add("o2/sp_bar", {t.B_norm});
    add("o2/Sig_bar", {t.G_norm});
    add("o2/g_grp", {t.B_norm});
    add("o2/a_star_attn", {t.B_attn, T});
    add("o2/v_star_attn", {t.B_attn, T});
    add("o2/d_bus", {t.S_cap});

    add("o2/rd_res_lin", {t.N_lin});
    add("o2/rd_u_norm", {t.B_norm});
    add("o2/rd_u_rope", {t.B_rope});
    add("o2/rd_u_gate", {t.B_swiglu});
    add("o2/rd_v_up", {t.B_swiglu});
    add("o2/rd_q_attn", {t.B_attn});
    add("o2/rd_k_attn", {t.B_attn});
    add("o2/rd_v_attn", {t.B_attn});

    add("o2/wr_y_emb", {t.B_emb_max});
    add("o2/wr_y_lin", {t.N_lin});
    add("o2/wr_y_norm", {t.B_norm});
    add("o2/wr_y_rope", {t.B_rope});
    add("o2/wr_y_swiglu", {t.B_swiglu});
    add("o2/wr_o_attn", {t.B_attn});

    ARCHZKP_CHECK(regs.size() == NUM_TREE2_TABLES);
    return regs;
}

std::vector<TableRegistration> build_tree3_regs(const TierConfig& t) {
    std::vector<TableRegistration> regs;
    regs.reserve(NUM_TREE3_TABLES);
    regs.push_back(TableRegistration::make("o3/u_tilde", {t.I_mm}));
    regs.push_back(TableRegistration::make("o3/w_tilde", {t.I_mm}));
    regs.push_back(TableRegistration::make("o3/x_tilde", {t.S_cap}));
    regs.push_back(TableRegistration::make("o3/wb_tilde", {t.R_cap}));
    return regs;
}

}  // namespace

// ============================================================================
// 5. OnlinePoolPlan::build & OnlinePoolsProof Wire Serialization
// ============================================================================

OnlinePoolPlan OnlinePoolPlan::build(const TierConfig& tier,
                                     const TokenizerDims& tok_dims,
                                     const SessionDims& sdims,
                                     uint64_t replica_max_openings,
                                     const RegimeParams& regime) {
    ARCHZKP_CHECK(tok_dims.D == tier.D);
    ARCHZKP_CHECK(is_pow2_u64(sdims.T) && sdims.T >= 2U);
    ARCHZKP_CHECK(is_pow2_u64(sdims.K_pad) && sdims.K_pad >= 1U);

    OnlinePoolPlan plan;
    plan.u16_plan = FlatPackPlan::build(build_u16_slice_specs(tier, tok_dims, sdims));
    plan.u12_plan = FlatPackPlan::build(build_u12_slice_specs(tier, sdims));
    plan.u8_plan = FlatPackPlan::build(build_u8_slice_specs(tier, tok_dims, sdims));
    plan.fn_plan = FlatPackPlan::build(build_fn_slice_specs(tier, sdims));

    uint32_t cur = T1_NUM_DIRECT_TABLES;
    plan.t1_u16_base = cur;
    cur += static_cast<uint32_t>(plan.u16_plan.num_chunks());
    plan.t1_u12_base = cur;
    cur += static_cast<uint32_t>(plan.u12_plan.num_chunks());
    plan.t1_u8_base = cur;
    cur += static_cast<uint32_t>(plan.u8_plan.num_chunks());
    plan.t1_fn_idx_base = cur;
    cur += static_cast<uint32_t>(plan.fn_plan.num_chunks());
    plan.t1_fn_val_base = cur;
    cur += static_cast<uint32_t>(plan.fn_plan.num_chunks());
    plan.t1_total_tables = cur;

    const uint32_t l_D = log2_exact_u64(tier.D);
    const uint32_t l_D2 = log2_exact_u64(tier.D / 2U);
    const uint32_t l_T = log2_exact_u64(sdims.T);
    const uint32_t l_Th = log2_exact_u64(sdims.T / 2U);
    const uint32_t l_K = log2_exact_u64(sdims.K_pad);
    const uint32_t l_V = log2_exact_u64(tok_dims.V_pad);
    const uint32_t l_S = log2_exact_u64(tier.S_cap);
    const uint32_t l_R = log2_exact_u64(tier.R_cap);
    const uint32_t l_I = log2_exact_u64(tier.I_mm);
    const uint32_t l_Nlin = log2_exact_u64(tier.N_lin);
    const uint32_t l_Bemb = log2_exact_u64(tier.B_emb_max);
    const uint32_t l_Bnorm = log2_exact_u64(tier.B_norm);
    const uint32_t l_Gnorm = log2_exact_u64(tier.G_norm);
    const uint32_t l_Brope = log2_exact_u64(tier.B_rope);
    const uint32_t l_Bswi = log2_exact_u64(tier.B_swiglu);
    const uint32_t l_Battn = log2_exact_u64(tier.B_attn);

    // Canonical 24 ZeroChecks
    plan.zc_metas = {{
        {ZeroCheckMode::POINTWISE, l_Bemb + l_T,                 1U, 1U,  3U},  // 0: s1/wid_emb
        {ZeroCheckMode::SUM,       l_K,                          2U, 2U,  2U},  // 1: s1/logit_br_lhs
        {ZeroCheckMode::SUM,       l_T,                          2U, 2U,  2U},  // 2: s1/logit_br_rhs
        {ZeroCheckMode::POINTWISE, l_K + l_V,                    2U, 2U,  7U},  // 3: s1/greedy_pw
        {ZeroCheckMode::SUM,       l_I + l_D,                    3U, 2U,  2U},  // 4: s2/mm_dot
        {ZeroCheckMode::SUM,       l_I,                          2U, 2U,  2U},  // 5: s2/mm_agg
        {ZeroCheckMode::POINTWISE, l_Nlin + l_T + l_D,           3U, 3U,  8U},  // 6: s2/lin_q_srs
        {ZeroCheckMode::POINTWISE, l_Nlin + l_T + l_D,           3U, 3U, 10U},  // 7: s2/lin_y_clp
        {ZeroCheckMode::SUM,       l_Bnorm + l_T + l_D,          3U, 2U,  1U},  // 8: s3/norm_sp_sum
        {ZeroCheckMode::SUM,       l_Bnorm,                      2U, 2U,  2U},  // 9: s3/norm_sig_agg
        {ZeroCheckMode::POINTWISE, l_Gnorm + l_T,                2U, 2U, 20U},  // 10: s3/norm_grp2_pw
        {ZeroCheckMode::POINTWISE, l_Bnorm + l_T + l_D,          3U, 3U, 18U},  // 11: s3/norm_slot3_pw
        {ZeroCheckMode::POINTWISE, l_Brope + l_T + l_D2,         3U, 3U, 30U},  // 12: s3/rope_half_pw
        {ZeroCheckMode::POINTWISE, l_Bswi + l_T + l_D,           3U, 3U, 17U},  // 13: s3/swiglu_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_T + l_D,          3U, 3U, 18U},  // 14: s4/attn_feat3_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_Th + l_T,         3U, 3U, 22U},  // 15: s4/attn_tri_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_Th,               2U, 2U, 13U},  // 16: s4/attn_diag_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_T,                3U, 3U,  9U},  // 17: s4/attn_row_pw
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T + l_D,   3U, 3U,  5U},  // 18: s4/attn_qk_tri
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_D,         3U, 2U,  2U},  // 19: s4/attn_qk_diag
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T,         3U, 2U,  2U},  // 20: s4/attn_z_sum
        {ZeroCheckMode::EQ_EVAL,   l_Battn + l_Th,               2U, 2U,  2U},  // 21: s4/attn_av_diag
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T,         3U, 3U,  4U},  // 22: s4/attn_av_tri
        {ZeroCheckMode::POINTWISE, l_S,                          2U, 2U,  3U},  // 23: s5/bus_inact
    }};

    // Canonical 13 LogUp-GKRs
    auto chunk_logs = [](const FlatPackPlan& fp) {
        std::vector<uint32_t> out;
        out.reserve(fp.num_chunks());
        for (uint64_t len : fp.chunk_lens) out.push_back(log2_exact_u64(len));
        return out;
    };

    plan.logup_metas = {{
        {{l_Bemb + l_T}, l_R + l_D},                                                       // 0: lu_emb
        {{l_I}, l_S},                                                                      // 1: lu_lin_u
        {{l_I}, l_R},                                                                      // 2: lu_lin_w
        {{l_I}, l_Nlin},                                                                   // 3: lu_lin_slot
        {{l_Bnorm}, l_Gnorm},                                                              // 4: lu_norm_ggrp
        {{l_Bnorm + l_T}, l_Gnorm + l_T},                                                  // 5: lu_norm_rslot
        {{l_Battn + l_T}, l_Battn + l_Th + l_T},                                           // 6: lu_attn_peak
        {{l_Nlin, l_Bnorm, l_Brope, l_Bswi, l_Bswi, l_Battn, l_Battn, l_Battn}, l_S},      // 7: lu_bus_reads
        {{l_Bemb, l_Nlin, l_Bnorm, l_Brope, l_Bswi, l_Battn, 0U}, l_S},                    // 8: lu_bus_writes
        {chunk_logs(plan.fn_plan), log2_exact_u64(T_FN_TOTAL_SIZE)},                       // 9: lu_fn
        {chunk_logs(plan.u12_plan), log2_exact_u64(T_U12_SIZE)},                           // 10: lu_u12
        {chunk_logs(plan.u8_plan), 8U},                                                    // 11: lu_u8
        {chunk_logs(plan.u16_plan), log2_exact_u64(T_U16_SIZE)},                           // 12: lu_u16
    }};

    // Build deterministic JointMatrixLayouts for Trees 0, 2, 3 and determine exact Tree 1 row count
    // so the PCS 4-tree Row-Merge mask-slot budget is computed dynamically and exactly (no hardcoded slack).
    plan.tree0_layout = build_static_master_layout(tier, replica_max_openings, regime);

    const uint64_t b_tail_onl = static_cast<uint64_t>(regime.q_pcs);
    const auto t1_regs = build_tree1_regs(tier, tok_dims, sdims, plan);
    uint64_t t1_elems = 0ULL;
    for (const auto& r : t1_regs) t1_elems += r.num_elems;
    const uint64_t t1_k_data = choose_tree1_k_data(t1_elems);

    const auto t2_regs = build_tree2_regs(tier, sdims);
    uint64_t t2_elems = 0ULL;
    for (const auto& r : t2_regs) t2_elems += r.num_elems;
    plan.tree2_layout = JointMatrixLayout::build(
        /*tree_id=*/2U, /*is_ext=*/true, t2_regs, choose_tree2_k_data(t2_elems), b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL);

    const auto t3_regs = build_tree3_regs(tier);
    uint64_t t3_elems = 0ULL;
    for (const auto& r : t3_regs) t3_elems += r.num_elems;
    plan.tree3_layout = JointMatrixLayout::build(
        /*tree_id=*/3U, /*is_ext=*/true, t3_regs, choose_tree3_k_data(t3_elems), b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL);

    // Tree 1's m_rows / log2_m_rows depend solely on (t1_regs, t1_k_data), never on min_mask_slots.
    const auto t1_probe = JointMatrixLayout::build(
        /*tree_id=*/1U, /*is_ext=*/false, t1_regs, t1_k_data, b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL);

    auto row_merge_slots_for = [](const JointMatrixLayout& lay) noexcept -> uint64_t {
        return (lay.log2_m_rows > 0U) ? (2ULL * static_cast<uint64_t>(lay.log2_m_rows) + 1ULL) : 0ULL;
    };
    const uint64_t pcs_row_merge_slots =
        3ULL +  // tree_sum_slots for trees 0, 1, 2 (non-last trees)
        row_merge_slots_for(plan.tree0_layout) +
        row_merge_slots_for(t1_probe) +
        row_merge_slots_for(plan.tree2_layout) +
        row_merge_slots_for(plan.tree3_layout);

    // Exact deterministic mask-slot budget (2 bridge scalars + all ZCs + all LogUps + exact PCS Row-Merge)
    uint64_t mask_slots = 2ULL;  // s_logit_bridge, s_attn_diag
    for (const auto& zm : plan.zc_metas) mask_slots += zc_mask_slots(zm);
    for (const auto& lm : plan.logup_metas) mask_slots += logup_mask_slots(lm);
    mask_slots += pcs_row_merge_slots;
    plan.required_mask_slots = mask_slots;

    plan.tree1_layout = JointMatrixLayout::build(
        /*tree_id=*/1U, /*is_ext=*/false, t1_regs, t1_k_data, b_tail_onl,
        regime, /*attach_periodic_mask=*/true, plan.required_mask_slots);
    ARCHZKP_CHECK(plan.tree1_layout.log2_m_rows == t1_probe.log2_m_rows);
    ARCHZKP_CHECK(plan.required_mask_slots <= plan.tree1_layout.max_usable_mask_slots(regime.q_pcs));

    return plan;
}

size_t OnlinePoolsProof::exact_wire_bytes(const TierConfig& tier,
                                          const TokenizerDims& tok_dims,
                                          const SessionDims& sdims,
                                          uint64_t replica_max_openings,
                                          const RegimeParams& regime) {
    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_max_openings, regime);
    size_t bytes = 3ULL * 32ULL + 2ULL * 24ULL;  // 3 Merkle roots + 2 masked bridge scalars
    for (const auto& zm : plan.zc_metas) {
        bytes += ZeroCheckProof::exact_wire_bytes(zm.num_vars, zm.degree, zm.priv_degree, zm.num_end_values);
    }
    for (const auto& lm : plan.logup_metas) {
        bytes += LogUpGkrProof::exact_wire_bytes(lm.query_log2_sizes, lm.table_log2_size);
    }
    const std::array<JointMatrixLayout, 4> layouts = {
        plan.tree0_layout, plan.tree1_layout, plan.tree2_layout, plan.tree3_layout,
    };
    bytes += BatSigmaPcsProof::exact_wire_bytes(layouts, regime);
    return bytes;
}

void OnlinePoolsProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(zc_proofs.size() == NUM_ONLINE_ZEROCHECKS);
    ARCHZKP_CHECK(logup_proofs.size() == NUM_ONLINE_LOGUPS);

    write_digest(w, tree1_root);
    write_digest(w, tree2_root);
    write_digest(w, tree3_root);
    write_ext_le(w, s_logit_bridge_shown);
    write_ext_le(w, s_attn_diag_shown);
    for (const auto& zp : zc_proofs) zp.serialize(w);
    for (const auto& lp : logup_proofs) lp.serialize(w);
    pcs_proof.serialize(w);
}

OnlinePoolsProof OnlinePoolsProof::deserialize(BinaryReader& r,
                                               const TierConfig& tier,
                                               const TokenizerDims& tok_dims,
                                               const SessionDims& sdims,
                                               uint64_t replica_max_openings,
                                               const RegimeParams& regime) {
    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_max_openings, regime);
    OnlinePoolsProof prf;
    prf.tree1_root = read_digest(r);
    prf.tree2_root = read_digest(r);
    prf.tree3_root = read_digest(r);
    prf.s_logit_bridge_shown = read_ext_canonical(r);
    prf.s_attn_diag_shown = read_ext_canonical(r);

    prf.zc_proofs.resize(NUM_ONLINE_ZEROCHECKS);
    for (size_t i = 0; i < NUM_ONLINE_ZEROCHECKS; ++i) {
        const auto& zm = plan.zc_metas[i];
        prf.zc_proofs[i] = ZeroCheckProof::deserialize(
            r, zm.mode, zm.num_vars, zm.degree, zm.priv_degree, zm.num_end_values);
    }

    prf.logup_proofs.resize(NUM_ONLINE_LOGUPS);
    for (size_t i = 0; i < NUM_ONLINE_LOGUPS; ++i) {
        const auto& lm = plan.logup_metas[i];
        prf.logup_proofs[i] = LogUpGkrProof::deserialize(r, lm.query_log2_sizes, lm.table_log2_size);
    }

    const std::array<JointMatrixLayout, 4> layouts = {
        plan.tree0_layout, plan.tree1_layout, plan.tree2_layout, plan.tree3_layout,
    };
    prf.pcs_proof = BatSigmaPcsProof::deserialize(r, layouts, regime);
    return prf;
}

}  // namespace archzkp

namespace archzkp {
namespace {

// ============================================================================
// 6. Prover Tree 1 Witness Materialization & Flat Packing
// ============================================================================

struct Tree1BuildOutput {
    JointMasterTree tree1;
    // Small public vectors reused across steps
    std::vector<Fp> q_tok_fp;
    std::vector<Fp> r_tok_fp;
    // Output-only K_pad Greedy int32 logits (for Tree 2 Z_logit_k_fold without re-extracting)
    std::vector<int32_t> z_logit_k_i32;
};

Tree1BuildOutput build_and_commit_tree1(const StaticModelBundle& model,
                                        const TokenizerSpec& tok,
                                        const BatchWitnessBus& bus,
                                        const std::vector<uint32_t>& prompt,
                                        const std::vector<uint32_t>& response,
                                        const OnlinePoolPlan& plan,
                                        const Seed256& online_prf_seed,
                                        bool prefer_cuda) {
    ARCHZKP_CHECK(bus.has_aux_tables);
    const auto& tier = model.tier;
    const uint32_t D = tier.D;
    const uint32_t Dh = D / 2U;
    const uint32_t T = bus.T;
    const uint32_t Th = T / 2U;
    const uint32_t K_pad = bus.K_pad;
    const uint32_t P_len = static_cast<uint32_t>(prompt.size());
    const uint32_t R_len = static_cast<uint32_t>(response.size());
    const uint32_t V_pad = tok.V_pad;
    const auto& luts = PublicLuts::instance();
    ARCHZKP_CHECK(luts.t_fn_out[0] == 0);

    Tree1BuildOutput out;
    out.q_tok_fp.resize(T);
    out.r_tok_fp.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        out.q_tok_fp[t] = Fp::from_raw_unchecked(bus.q_tok[t]);
        out.r_tok_fp[t] = Fp::from_raw_unchecked(bus.r_tok[t]);
    }

    // Allocate flat table storage for Tree 1
    std::vector<std::vector<Fp>> tables(plan.t1_total_tables);
    for (uint32_t id = 0; id < plan.t1_total_tables; ++id) {
        tables[id].assign(static_cast<size_t>(plan.tree1_layout.tables[id].num_elems), Fp::zero());
    }

    auto u16_ptr = [&](U16SliceId sid) -> Fp* {
        const auto& pl = plan.u16_plan.slice(sid);
        return tables[plan.t1_u16_base + pl.chunk_idx].data() + pl.offset;
    };
    auto u12_ptr = [&](U12SliceId sid) -> Fp* {
        const auto& pl = plan.u12_plan.slice(sid);
        return tables[plan.t1_u12_base + pl.chunk_idx].data() + pl.offset;
    };
    auto u8_ptr = [&](U8SliceId sid) -> Fp* {
        const auto& pl = plan.u8_plan.slice(sid);
        return tables[plan.t1_u8_base + pl.chunk_idx].data() + pl.offset;
    };
    auto fn_idx_ptr = [&](FnSliceId sid) -> Fp* {
        const auto& pl = plan.fn_plan.slice(sid);
        return tables[plan.t1_fn_idx_base + pl.chunk_idx].data() + pl.offset;
    };
    auto fn_val_ptr = [&](FnSliceId sid) -> Fp* {
        const auto& pl = plan.fn_plan.slice(sid);
        return tables[plan.t1_fn_val_base + pl.chunk_idx].data() + pl.offset;
    };

    auto copy_i32_to_fp = [](const std::vector<int32_t>& src, std::vector<Fp>& dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_signed(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_i64_to_fp = [](const std::vector<int64_t>& src, std::vector<Fp>& dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_signed(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_u32_to_fp = [](const std::vector<uint32_t>& src, std::vector<Fp>& dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_raw_unchecked(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_u64_to_fp = [](const std::vector<uint64_t>& src, std::vector<Fp>& dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp(src[static_cast<size_t>(i)]);
        }
    };

    // --- Step 1: Global Bus, EmbedPool & Output-Only K_pad Greedy ---
    copy_i32_to_fp(bus.X, tables[T1_X]);
    copy_u32_to_fp(bus.wid_emb, tables[T1_WID_EMB]);
    copy_i32_to_fp(bus.Y_emb, tables[T1_Y_EMB]);

    out.z_logit_k_i32.assign(static_cast<size_t>(K_pad) * V_pad, 0);
    Fp* dg_l0_p = u16_ptr(U16_GREEDY_DG_L0);
    Fp* dg_l1_p = u8_ptr(U8_GREEDY_DG_L1);
    for (uint32_t k = 0; k < R_len; ++k) {
        const uint32_t t_pos = P_len - 1U + k;
        const int32_t zs = bus.z_star[t_pos];
        tables[T1_Z_STAR_K][k] = Fp::from_signed(zs);
        const int32_t* z_src = bus.Z_logit.data() + static_cast<size_t>(t_pos) * V_pad;
        int32_t* z_dst_i32 = out.z_logit_k_i32.data() + static_cast<size_t>(k) * V_pad;
        std::memcpy(z_dst_i32, z_src, static_cast<size_t>(V_pad) * sizeof(int32_t));
        const int64_t* dg_src = bus.delta_greedy.data() + static_cast<size_t>(t_pos) * V_pad;
        Fp* z_dst_fp = tables[T1_Z_LOGIT_K].data() + static_cast<size_t>(k) * V_pad;
        Fp* l0_row = dg_l0_p + static_cast<size_t>(k) * V_pad;
        Fp* l1_row = dg_l1_p + static_cast<size_t>(k) * V_pad;
        for (uint32_t v = 0; v < V_pad; ++v) {
            z_dst_fp[v] = Fp::from_signed(z_src[v]);
            const int64_t dg = dg_src[v];
            ARCHZKP_CHECK(dg >= 0LL && dg < (1LL << 24));
            const uint64_t udg = static_cast<uint64_t>(dg);
            l0_row[v] = Fp::from_raw_unchecked(udg & 0xFFFFULL);
            l1_row[v] = Fp::from_raw_unchecked((udg >> 16) & 0xFFULL);
        }
    }

    // --- Step 2: LinearPool ---
    copy_i64_to_fp(bus.Acc_lin, tables[T1_ACC_LIN]);
    copy_i32_to_fp(bus.Res_lin, tables[T1_RES_LIN]);
    {
        const size_t n = bus.Acc_lin.size();
        Fp* q_ylo = u16_ptr(U16_LIN_Q_YLO);
        Fp* q_yhi = u8_ptr(U8_LIN_Q_YHI);
        Fp* q_r = u12_ptr(U12_LIN_Q_R);
        Fp* q_s = tables[T1_LIN_Q_S].data();
        Fp* q_d0 = u16_ptr(U16_LIN_Q_D0);
        Fp* q_d1 = u16_ptr(U16_LIN_Q_D1);
        Fp* q_d2 = u16_ptr(U16_LIN_Q_D2);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && n >= 65536ULL && is_cuda_available()) {
            cuda::cuda_sat_round_shift12_witness(
                bus.Acc_lin,
                std::span<Fp>(q_ylo, n), std::span<Fp>(q_yhi, n), std::span<Fp>(q_r, n),
                std::span<Fp>(q_s, n), std::span<Fp>(q_d0, n), std::span<Fp>(q_d1, n),
                std::span<Fp>(q_d2, n));
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                const size_t ui = static_cast<size_t>(i);
                sat_round_shift12_elem(bus.Acc_lin[ui], q_ylo[ui], q_yhi[ui], q_r[ui],
                                       q_s[ui], q_d0[ui], q_d1[ui], q_d2[ui]);
            }
        }

        Fp* y_lo = u16_ptr(U16_LIN_Y_LO);
        Fp* y_hi = u8_ptr(U8_LIN_Y_HI);
        Fp* y_s = tables[T1_LIN_Y_S].data();
        Fp* y_d0 = u16_ptr(U16_LIN_Y_D0);
        Fp* y_d1 = u16_ptr(U16_LIN_Y_D1);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            const size_t ui = static_cast<size_t>(i);
            clamp_int24_elem(bus.Z_lin[ui], y_lo[ui], y_hi[ui], y_s[ui], y_d0[ui], y_d1[ui]);
        }
    }

    // --- Step 3A: RMSNorm ---
    copy_i32_to_fp(bus.U_norm, tables[T1_U_NORM]);
    copy_i32_to_fp(bus.U_eff, tables[T1_U_EFF]);
    copy_u64_to_fp(bus.sigma_part, tables[T1_SIGMA_PART]);
    copy_u64_to_fp(bus.r_slot, tables[T1_R_SLOT]);
    copy_u64_to_fp(bus.Sigma_grp, tables[T1_SIGMA_GRP]);
    copy_u64_to_fp(bus.b_odd, tables[T1_B_ODD]);
    copy_u64_to_fp(bus.r_inv, tables[T1_NORM_R_INV]);
    {
        const size_t g2 = static_cast<size_t>(tier.G_norm) * T;
        Fp* sg0 = u16_ptr(U16_NORM_SG_L0);
        Fp* sg1 = u16_ptr(U16_NORM_SG_L1);
        Fp* sgm0 = u16_ptr(U16_NORM_SGM1_L0);
        Fp* sgm1 = u16_ptr(U16_NORM_SGM1_L1);
        Fp* rs0 = u16_ptr(U16_NORM_RS_L0);
        Fp* rs1 = u16_ptr(U16_NORM_RS_L1);
        Fp* gs0 = u16_ptr(U16_NORM_GS_L0);
        Fp* gs1 = u16_ptr(U16_NORM_GS_L1);
        Fp* hh0 = u16_ptr(U16_NORM_HH_L0);
        Fp* hh1 = u16_ptr(U16_NORM_HH_L1);
        Fp* ri0 = u16_ptr(U16_NORM_RI_L0);
        Fp* ri1 = u16_ptr(U16_NORM_RI_L1);
        Fp* rm0 = u16_ptr(U16_NORM_RM_L0);
        Fp* rm1 = u16_ptr(U16_NORM_RM_L1);
        Fp* gi0 = u16_ptr(U16_NORM_GI_L0);
        Fp* gi1 = u16_ptr(U16_NORM_GI_L1);

        for (size_t i = 0; i < g2; ++i) {
            const uint64_t Sig = bus.Sigma_grp[i];
            const uint64_t sg = bus.sigma_grp[i];
            ARCHZKP_CHECK(sg >= 1ULL && sg < kShift32);
            const uint64_t sgm = sg - 1ULL;
            const uint64_t rs = Sig - sg * sg;
            const uint64_t gs = 2ULL * sg - rs;
            const uint64_t hh = bus.h_half[i];
            const uint64_t ri = bus.r_inv[i];
            const uint64_t rm = bus.rem_inv[i];
            ARCHZKP_CHECK(rm < sg && ri < kShift32 && rs < kShift32 && gs < kShift32);
            const uint64_t gi = sg - 1ULL - rm;

            sg0[i] = Fp::from_raw_unchecked(sg & 0xFFFFULL);
            sg1[i] = Fp::from_raw_unchecked((sg >> 16) & 0xFFFFULL);
            sgm0[i] = Fp::from_raw_unchecked(sgm & 0xFFFFULL);
            sgm1[i] = Fp::from_raw_unchecked((sgm >> 16) & 0xFFFFULL);
            rs0[i] = Fp::from_raw_unchecked(rs & 0xFFFFULL);
            rs1[i] = Fp::from_raw_unchecked((rs >> 16) & 0xFFFFULL);
            gs0[i] = Fp::from_raw_unchecked(gs & 0xFFFFULL);
            gs1[i] = Fp::from_raw_unchecked((gs >> 16) & 0xFFFFULL);
            hh0[i] = Fp::from_raw_unchecked(hh & 0xFFFFULL);
            hh1[i] = Fp::from_raw_unchecked((hh >> 16) & 0xFFFFULL);
            ri0[i] = Fp::from_raw_unchecked(ri & 0xFFFFULL);
            ri1[i] = Fp::from_raw_unchecked((ri >> 16) & 0xFFFFULL);
            rm0[i] = Fp::from_raw_unchecked(rm & 0xFFFFULL);
            rm1[i] = Fp::from_raw_unchecked((rm >> 16) & 0xFFFFULL);
            gi0[i] = Fp::from_raw_unchecked(gi & 0xFFFFULL);
            gi1[i] = Fp::from_raw_unchecked((gi >> 16) & 0xFFFFULL);
        }

        Fp* nm_ylo = u16_ptr(U16_NORM_NM_YLO);
        Fp* nm_yhi = u8_ptr(U8_NORM_NM_YHI);
        Fp* nm_r = u12_ptr(U12_NORM_NM_R);
        Fp* nm_s = tables[T1_NORM_NM_S].data();
        Fp* nm_d0 = u16_ptr(U16_NORM_NM_D0);
        Fp* nm_d1 = u16_ptr(U16_NORM_NM_D1);
        Fp* nm_d2 = u16_ptr(U16_NORM_NM_D2);

        Fp* yn_ylo = u16_ptr(U16_NORM_YN_YLO);
        Fp* yn_yhi = u8_ptr(U8_NORM_YN_YHI);
        Fp* yn_r = u12_ptr(U12_NORM_YN_R);
        Fp* yn_s = tables[T1_NORM_YN_S].data();
        Fp* yn_d0 = u16_ptr(U16_NORM_YN_D0);
        Fp* yn_d1 = u16_ptr(U16_NORM_YN_D1);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.B_norm >= 32U)
#endif
        for (int64_t u_i = 0; u_i < static_cast<int64_t>(tier.B_norm); ++u_i) {
            const uint32_t u = static_cast<uint32_t>(u_i);
            const int32_t* gam = model.gamma.data() + static_cast<size_t>(u) * D;
            for (uint32_t t = 0; t < T; ++t) {
                const int64_t rsl = static_cast<int64_t>(bus.r_slot[static_cast<size_t>(u) * T + t]);
                const size_t base = (static_cast<size_t>(u) * T + t) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    const size_t idx = base + c;
                    const int64_t acc_nm = static_cast<int64_t>(bus.U_eff[idx]) * rsl;
                    sat_round_shift12_elem(acc_nm, nm_ylo[idx], nm_yhi[idx], nm_r[idx],
                                           nm_s[idx], nm_d0[idx], nm_d1[idx], nm_d2[idx]);

                    const int64_t acc_yn = static_cast<int64_t>(bus.N_mid[idx]) * static_cast<int64_t>(gam[c]);
                    Fp yn_d2_dummy;
                    sat_round_shift12_elem(acc_yn, yn_ylo[idx], yn_yhi[idx], yn_r[idx],
                                           yn_s[idx], yn_d0[idx], yn_d1[idx], yn_d2_dummy);
                    ARCHZKP_CHECK(yn_d2_dummy.is_zero());
                }
            }
        }
    }

    // --- Step 3B: RoPE (LSB-Parity Optimization #11) ---
    copy_i32_to_fp(bus.U_rope, tables[T1_U_ROPE]);
    {
        Fp* yr_lo = u16_ptr(U16_ROPE_Y_LO);
        Fp* yr_hi = u8_ptr(U8_ROPE_Y_HI);
        const size_t r3 = static_cast<size_t>(tier.B_rope) * T * D;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (r3 >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(r3); ++i) {
            const uint64_t y_u24 = static_cast<uint64_t>(static_cast<int64_t>(bus.Y_rope[static_cast<size_t>(i)]) + INT24_MAX + 1LL);
            yr_lo[i] = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
            yr_hi[i] = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
        }

        Fp* qrot_lo = u16_ptr(U16_ROPE_QROT_LO);
        Fp* qrot_hi = u8_ptr(U8_ROPE_QROT_HI);
        Fp* phi_p = u16_ptr(U16_ROPE_PHI);
        Fp* lo_p = u16_ptr(U16_ROPE_LOROT);
        Fp* cr_lo = u16_ptr(U16_ROPE_CR_LO);
        Fp* cr_hi = tables[T1_ROPE_CR_HI].data();
        Fp* sr_lo = u16_ptr(U16_ROPE_SR_LO);
        Fp* sr_hi = tables[T1_ROPE_SR_HI].data();
        Fp* r_crot = u12_ptr(U12_ROPE_R_CROT);
        Fp* r_srot = u12_ptr(U12_ROPE_R_SROT);
        Fp* ye_s = tables[T1_ROPE_YE_S].data();
        Fp* ye_d0 = u16_ptr(U16_ROPE_YE_D0);
        Fp* ye_d1 = u16_ptr(U16_ROPE_YE_D1);
        Fp* r_ye = u12_ptr(U12_ROPE_R_YE);
        Fp* yo_s = tables[T1_ROPE_YO_S].data();
        Fp* yo_d0 = u16_ptr(U16_ROPE_YO_D0);
        Fp* yo_d1 = u16_ptr(U16_ROPE_YO_D1);
        Fp* r_yo = u12_ptr(U12_ROPE_R_YO);
        Fp* cos_idx = fn_idx_ptr(FN_ROPE_COS);
        Fp* cos_val = fn_val_ptr(FN_ROPE_COS);
        Fp* sin_idx = fn_idx_ptr(FN_ROPE_SIN);
        Fp* sin_val = fn_val_ptr(FN_ROPE_SIN);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.B_rope >= 16U)
#endif
        for (int64_t u_i = 0; u_i < static_cast<int64_t>(tier.B_rope); ++u_i) {
            const uint32_t u = static_cast<uint32_t>(u_i);
            const int64_t amp = static_cast<int64_t>(model.rope_amp[u]);
            for (uint32_t t = 0; t < T; ++t) {
                const size_t base_h = (static_cast<size_t>(u) * T + t) * Dh;
                const size_t base_d = (static_cast<size_t>(u) * T + t) * D;
                for (uint32_t m = 0; m < Dh; ++m) {
                    const size_t ih = base_h + m;
                    const uint32_t qr = bus.q_rot[ih];
                    const uint32_t pr = bus.phi_rot[ih];
                    const uint32_t lr = bus.lo_rot[ih];
                    ARCHZKP_CHECK(qr < (1U << 24));
                    qrot_lo[ih] = Fp::from_raw_unchecked(qr & 0xFFFFULL);
                    qrot_hi[ih] = Fp::from_raw_unchecked((qr >> 16) & 0xFFULL);
                    phi_p[ih] = Fp::from_raw_unchecked(pr);
                    lo_p[ih] = Fp::from_raw_unchecked(lr);

                    cos_idx[ih] = Fp::from_raw_unchecked(T_FN_COS_OFFSET + pr);
                    cos_val[ih] = Fp::from_signed(bus.c_raw[ih]);
                    sin_idx[ih] = Fp::from_raw_unchecked(T_FN_SIN_OFFSET + pr);
                    sin_val[ih] = Fp::from_signed(bus.s_raw[ih]);

                    const int64_t acc_c = static_cast<int64_t>(bus.c_raw[ih]) * amp + Q12_HALF;
                    const int64_t cr = acc_c >> Q12_SHIFT;
                    const uint64_t rc = static_cast<uint64_t>(acc_c - (cr << Q12_SHIFT));
                    ARCHZKP_CHECK(cr == bus.c_rot[ih] && cr >= -65536LL && cr <= 65535LL);
                    const uint64_t cr_sh = static_cast<uint64_t>(cr + 65536LL);
                    cr_lo[ih] = Fp::from_raw_unchecked(cr_sh & 0xFFFFULL);
                    cr_hi[ih] = Fp::from_raw_unchecked((cr_sh >> 16) & 1ULL);
                    r_crot[ih] = Fp::from_raw_unchecked(rc);

                    const int64_t acc_s = static_cast<int64_t>(bus.s_raw[ih]) * amp + Q12_HALF;
                    const int64_t sr = acc_s >> Q12_SHIFT;
                    const uint64_t rs = static_cast<uint64_t>(acc_s - (sr << Q12_SHIFT));
                    ARCHZKP_CHECK(sr == bus.s_rot[ih] && sr >= -65536LL && sr <= 65535LL);
                    const uint64_t sr_sh = static_cast<uint64_t>(sr + 65536LL);
                    sr_lo[ih] = Fp::from_raw_unchecked(sr_sh & 0xFFFFULL);
                    sr_hi[ih] = Fp::from_raw_unchecked((sr_sh >> 16) & 1ULL);
                    r_srot[ih] = Fp::from_raw_unchecked(rs);

                    const int64_t ue = static_cast<int64_t>(bus.U_rope[base_d + 2U * m]);
                    const int64_t uo = static_cast<int64_t>(bus.U_rope[base_d + 2U * m + 1U]);
                    Fp dum_lo, dum_hi, dum_d2;
                    sat_round_shift12_elem(ue * cr - uo * sr, dum_lo, dum_hi, r_ye[ih],
                                           ye_s[ih], ye_d0[ih], ye_d1[ih], dum_d2);
                    ARCHZKP_CHECK(dum_d2.is_zero());
                    sat_round_shift12_elem(ue * sr + uo * cr, dum_lo, dum_hi, r_yo[ih],
                                           yo_s[ih], yo_d0[ih], yo_d1[ih], dum_d2);
                    ARCHZKP_CHECK(dum_d2.is_zero());
                }
            }
        }
    }

    // --- Step 3C: SwiGLU ---
    copy_i32_to_fp(bus.U_gate, tables[T1_U_GATE]);
    copy_i32_to_fp(bus.V_up, tables[T1_V_UP]);
    {
        const size_t n = bus.U_gate.size();
        Fp* x_lo = u16_ptr(U16_SWI_X_LO);
        Fp* x_hi = tables[T1_SWI_X_HI].data();
        Fp* s_neg = tables[T1_SWI_S_NEG].data();
        Fp* s_pos = tables[T1_SWI_S_POS].data();
        Fp* sd0 = u16_ptr(U16_SWI_SD0);
        Fp* sd1 = u16_ptr(U16_SWI_SD1);
        Fp* f_idx = fn_idx_ptr(FN_SWI_SILU);
        Fp* f_val = fn_val_ptr(FN_SWI_SILU);
        Fp* y_lo = u16_ptr(U16_SWI_YLO);
        Fp* y_hi = u8_ptr(U8_SWI_YHI);
        Fp* r_p = u12_ptr(U12_SWI_R);
        Fp* y_s = tables[T1_SWI_Y_S].data();
        Fp* d0 = u16_ptr(U16_SWI_D0);
        Fp* d1 = u16_ptr(U16_SWI_D1);
        Fp* d2 = u8_ptr(U8_SWI_D2);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            const size_t ui = static_cast<size_t>(i);
            const int32_t g = bus.U_gate[ui];
            uint32_t xi = 0U;
            uint32_t sn = 0U;
            uint32_t sp = 0U;
            uint64_t ds = 0ULL;
            if (g < -65536) {
                sn = 1U;
                xi = 0U;
                ds = static_cast<uint64_t>(-65537LL - static_cast<int64_t>(g));
            } else if (g > 65535) {
                sp = 1U;
                xi = 131071U;
                ds = static_cast<uint64_t>(static_cast<int64_t>(g) - 65536LL);
            } else {
                xi = static_cast<uint32_t>(g + 65536);
            }
            x_lo[ui] = Fp::from_raw_unchecked(xi & 0xFFFFU);
            x_hi[ui] = Fp::from_raw_unchecked((xi >> 16) & 1U);
            s_neg[ui] = Fp::from_raw_unchecked(sn);
            s_pos[ui] = Fp::from_raw_unchecked(sp);
            sd0[ui] = Fp::from_raw_unchecked(ds & 0xFFFFULL);
            sd1[ui] = Fp::from_raw_unchecked((ds >> 16) & 0xFFFFULL);
            f_idx[ui] = Fp::from_raw_unchecked(xi);
            f_val[ui] = Fp::from_signed(luts.t_fn_out[T_FN_SILU_OFFSET + xi]);

            const int64_t prod = static_cast<int64_t>(bus.S_silu[ui]) * static_cast<int64_t>(bus.V_up[ui]);
            Fp d2_fp;
            sat_round_shift12_elem(prod, y_lo[ui], y_hi[ui], r_p[ui], y_s[ui], d0[ui], d1[ui], d2_fp);
            ARCHZKP_CHECK(d2_fp.v < 256ULL);
            d2[ui] = d2_fp;
        }
    }

    // --- Step 4: Folded Lower-Triangular (T^2/2) + Diagonal (T/2) AttentionPool ---
    copy_i32_to_fp(bus.Q_attn, tables[T1_Q_ATTN]);
    copy_i32_to_fp(bus.K_attn, tables[T1_K_ATTN]);
    copy_i32_to_fp(bus.V_attn, tables[T1_V_ATTN]);
    copy_i64_to_fp(bus.Acc_attn, tables[T1_ACC_ATTN]);
    copy_i64_to_fp(bus.m_max, tables[T1_ATTN_MMAX]);
    copy_u32_to_fp(bus.j_peak, tables[T1_ATTN_JPEAK]);
    copy_i64_to_fp(bus.Z_attn, tables[T1_ATTN_Z]);
    {
        Fp* qh_ylo = u16_ptr(U16_ATTN_QH_YLO);
        Fp* qh_yhi = u8_ptr(U8_ATTN_QH_YHI);
        Fp* qh_r = u12_ptr(U12_ATTN_QH_R);
        Fp* qh_s = tables[T1_ATTN_QH_S].data();
        Fp* qh_d0 = u16_ptr(U16_ATTN_QH_D0);
        Fp* qh_d1 = u16_ptr(U16_ATTN_QH_D1);
        Fp* oa_ylo = u16_ptr(U16_ATTN_OA_YLO);
        Fp* oa_yhi = u8_ptr(U8_ATTN_OA_YHI);
        Fp* ra0 = u16_ptr(U16_ATTN_RA_L0);
        Fp* ra1 = u16_ptr(U16_ATTN_RA_L1);
        Fp* ra2 = u8_ptr(U8_ATTN_RA_L2);
        Fp* rg0 = u16_ptr(U16_ATTN_RG_L0);
        Fp* rg1 = u16_ptr(U16_ATTN_RG_L1);
        Fp* rg2 = u8_ptr(U8_ATTN_RG_L2);

        Fp* din0 = u16_ptr(U16_ATTN_DIN_L0);
        Fp* din1 = u8_ptr(U8_ATTN_DIN_L1);
        Fp* dout0 = u16_ptr(U16_ATTN_DOUT_L0);
        Fp* dout1 = u8_ptr(U8_ATTN_DOUT_L1);
        Fp* sqk0 = u16_ptr(U16_ATTN_SQK_L0);
        Fp* sqk1 = u16_ptr(U16_ATTN_SQK_L1);
        Fp* sqk2 = u16_ptr(U16_ATTN_SQK_L2);
        Fp* rqk_p = u12_ptr(U12_ATTN_R_QK);
        Fp* uidx_p = u16_ptr(U16_ATTN_UIDX);
        Fp* db0 = u16_ptr(U16_ATTN_DBIG_L0);
        Fp* db1 = u16_ptr(U16_ATTN_DBIG_L1);
        Fp* db2 = u16_ptr(U16_ATTN_DBIG_L2);
        Fp* exp_idx = fn_idx_ptr(FN_ATTN_EXP_TRI);
        Fp* exp_val = fn_val_ptr(FN_ATTN_EXP_TRI);

        Fp* sqkd0 = u16_ptr(U16_ATTN_SQKD_L0);
        Fp* sqkd1 = u16_ptr(U16_ATTN_SQKD_L1);
        Fp* sqkd2 = u16_ptr(U16_ATTN_SQKD_L2);
        Fp* rqkd_p = u12_ptr(U12_ATTN_R_QK_DIAG);
        Fp* uidxd_p = u16_ptr(U16_ATTN_UIDX_D);
        Fp* dbd0 = u16_ptr(U16_ATTN_DBIGD_L0);
        Fp* dbd1 = u16_ptr(U16_ATTN_DBIGD_L1);
        Fp* dbd2 = u16_ptr(U16_ATTN_DBIGD_L2);
        Fp* expd_idx = fn_idx_ptr(FN_ATTN_EXP_DIAG);
        Fp* expd_val = fn_val_ptr(FN_ATTN_EXP_DIAG);

        Fp* dpk0 = u16_ptr(U16_ATTN_DPK_L0);
        Fp* dpk1 = u8_ptr(U8_ATTN_DPK_L1);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.B_attn >= 8U)
#endif
        for (int64_t h_i = 0; h_i < static_cast<int64_t>(tier.B_attn); ++h_i) {
            const uint32_t h = static_cast<uint32_t>(h_i);
            const int64_t qsc = static_cast<int64_t>(model.q_scale[h]);

            // 3D (B_attn, T, D)
            for (uint32_t t = 0; t < T; ++t) {
                const uint64_t two_z = static_cast<uint64_t>(2LL * bus.Z_attn[static_cast<size_t>(h) * T + t]);
                ARCHZKP_CHECK(two_z >= 1ULL);
                const size_t base = (static_cast<size_t>(h) * T + t) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    const size_t idx = base + c;
                    Fp d2_dum;
                    sat_round_shift12_elem(static_cast<int64_t>(bus.Q_attn[idx]) * qsc,
                                           qh_ylo[idx], qh_yhi[idx], qh_r[idx], qh_s[idx],
                                           qh_d0[idx], qh_d1[idx], d2_dum);
                    ARCHZKP_CHECK(d2_dum.is_zero());

                    const uint64_t o_u24 = static_cast<uint64_t>(static_cast<int64_t>(bus.O_attn[idx]) + INT24_MAX + 1LL);
                    oa_ylo[idx] = Fp::from_raw_unchecked(o_u24 & 0xFFFFULL);
                    oa_yhi[idx] = Fp::from_raw_unchecked((o_u24 >> 16) & 0xFFULL);

                    const uint64_t rem = bus.rem_attn[idx];
                    ARCHZKP_CHECK(rem < two_z && (two_z >> 32) < 256ULL);
                    const uint64_t rg = two_z - 1ULL - rem;
                    ra0[idx] = Fp::from_raw_unchecked(rem & 0xFFFFULL);
                    ra1[idx] = Fp::from_raw_unchecked((rem >> 16) & 0xFFFFULL);
                    ra2[idx] = Fp::from_raw_unchecked((rem >> 32) & 0xFFULL);
                    rg0[idx] = Fp::from_raw_unchecked(rg & 0xFFFFULL);
                    rg1[idx] = Fp::from_raw_unchecked((rg >> 16) & 0xFFFFULL);
                    rg2[idx] = Fp::from_raw_unchecked((rg >> 32) & 0xFFULL);
                }
            }

            // Triangle (B_attn, T/2, T)
            for (uint32_t a = 0; a < Th; ++a) {
                for (uint32_t b = 0; b < T; ++b) {
                    const bool is_le = (b <= a);
                    const uint32_t t_orig = is_le ? a : (T - 1U - a);
                    const uint32_t j_orig = is_le ? b : (T - 1U - b);
                    const size_t src_ij = (static_cast<size_t>(h) * T + t_orig) * T + j_orig;
                    const size_t dst_ab = (static_cast<size_t>(h) * Th + a) * T + b;

                    tables[T1_ATTN_MWIN][dst_ab] = Fp::from_raw_unchecked(bus.M_win[src_ij]);
                    tables[T1_ATTN_SQK][dst_ab] = Fp::from_signed(bus.S_qk[src_ij]);
                    tables[T1_ATTN_UDIFF][dst_ab] = Fp::from_signed(bus.u_diff[src_ij]);
                    tables[T1_ATTN_BBIG][dst_ab] = Fp::from_raw_unchecked(bus.b_big[src_ij]);
                    tables[T1_ATTN_E_TRI][dst_ab] = Fp::from_raw_unchecked(bus.E_attn[src_ij]);

                    const uint32_t di = bus.d_in[src_ij];
                    const uint32_t do_ = bus.d_out[src_ij];
                    ARCHZKP_CHECK(di < (1U << 24) && do_ < (1U << 24));
                    din0[dst_ab] = Fp::from_raw_unchecked(di & 0xFFFFU);
                    din1[dst_ab] = Fp::from_raw_unchecked((di >> 16) & 0xFFU);
                    dout0[dst_ab] = Fp::from_raw_unchecked(do_ & 0xFFFFU);
                    dout1[dst_ab] = Fp::from_raw_unchecked((do_ >> 16) & 0xFFU);

                    const int64_t sqk_sh_i = bus.S_qk[src_ij] + static_cast<int64_t>(kShift47);
                    ARCHZKP_CHECK(sqk_sh_i >= 0LL && static_cast<uint64_t>(sqk_sh_i) < (1ULL << 48));
                    const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                    sqk0[dst_ab] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
                    sqk1[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
                    sqk2[dst_ab] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);

                    ARCHZKP_CHECK(bus.r_qk[src_ij] >= 0LL && bus.r_qk[src_ij] < 4096LL);
                    rqk_p[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(bus.r_qk[src_ij]));

                    const uint32_t ui = bus.u_idx[src_ij];
                    uidx_p[dst_ab] = Fp::from_raw_unchecked(ui);
                    exp_idx[dst_ab] = Fp::from_raw_unchecked(T_FN_EXP18_OFFSET + ui);
                    exp_val[dst_ab] = Fp::from_raw_unchecked(bus.raw_exp[src_ij]);

                    ARCHZKP_CHECK(bus.d_big[src_ij] >= 0LL && static_cast<uint64_t>(bus.d_big[src_ij]) < (1ULL << 48));
                    const uint64_t dbg = static_cast<uint64_t>(bus.d_big[src_ij]);
                    db0[dst_ab] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
                    db1[dst_ab] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
                    db2[dst_ab] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
                }
            }

            // Upper-half Diagonal (B_attn, T/2): t = T/2 + a, j = T/2 + a
            for (uint32_t a = 0; a < Th; ++a) {
                const uint32_t t_orig = Th + a;
                const size_t src_ij = (static_cast<size_t>(h) * T + t_orig) * T + t_orig;
                const size_t dst_d = static_cast<size_t>(h) * Th + a;

                tables[T1_ATTN_SQK_DIAG][dst_d] = Fp::from_signed(bus.S_qk[src_ij]);
                tables[T1_ATTN_BBIG_DIAG][dst_d] = Fp::from_raw_unchecked(bus.b_big[src_ij]);
                tables[T1_ATTN_E_DIAG][dst_d] = Fp::from_raw_unchecked(bus.E_attn[src_ij]);

                const int64_t sqk_sh_i = bus.S_qk[src_ij] + static_cast<int64_t>(kShift47);
                ARCHZKP_CHECK(sqk_sh_i >= 0LL && static_cast<uint64_t>(sqk_sh_i) < (1ULL << 48));
                const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                sqkd0[dst_d] = Fp::from_raw_unchecked(sqk_sh & 0xFFFFULL);
                sqkd1[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 16) & 0xFFFFULL);
                sqkd2[dst_d] = Fp::from_raw_unchecked((sqk_sh >> 32) & 0xFFFFULL);

                rqkd_p[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(bus.r_qk[src_ij]));
                const uint32_t ui = bus.u_idx[src_ij];
                uidxd_p[dst_d] = Fp::from_raw_unchecked(ui);
                expd_idx[dst_d] = Fp::from_raw_unchecked(T_FN_EXP18_OFFSET + ui);
                expd_val[dst_d] = Fp::from_raw_unchecked(bus.raw_exp[src_ij]);

                const uint64_t dbg = static_cast<uint64_t>(bus.d_big[src_ij]);
                dbd0[dst_d] = Fp::from_raw_unchecked(dbg & 0xFFFFULL);
                dbd1[dst_d] = Fp::from_raw_unchecked((dbg >> 16) & 0xFFFFULL);
                dbd2[dst_d] = Fp::from_raw_unchecked((dbg >> 32) & 0xFFFFULL);
            }

            // Per-row peak routing (B_attn, T)
            for (uint32_t t = 0; t < T; ++t) {
                const size_t ht = static_cast<size_t>(h) * T + t;
                const uint32_t jp = bus.j_peak[ht];
                const uint32_t b_t_hi = (t >= Th) ? 1U : 0U;
                const uint32_t b_tri = (b_t_hi == 1U && jp == t) ? 0U : 1U;
                tables[T1_ATTN_BPK_TRI][ht] = Fp::from_raw_unchecked(b_tri);
                if (b_tri == 1U) {
                    const uint32_t apk = (b_t_hi == 0U) ? t : (T - 1U - t);
                    const uint32_t bpk = (b_t_hi == 0U) ? jp : (T - 1U - jp);
                    ARCHZKP_CHECK(t >= jp + b_t_hi);
                    const uint32_t dpk = t - jp - b_t_hi;
                    tables[T1_ATTN_APK][ht] = Fp::from_raw_unchecked(apk);
                    tables[T1_ATTN_BPK][ht] = Fp::from_raw_unchecked(bpk);
                    dpk0[ht] = Fp::from_raw_unchecked(dpk & 0xFFFFU);
                    dpk1[ht] = Fp::from_raw_unchecked((dpk >> 16) & 0xFFU);
                    const size_t dst_ab = (static_cast<size_t>(h) * Th + apk) * T + bpk;
                    tables[T1_M_ATTN_PEAK][dst_ab] += Fp::one();
                } else {
                    tables[T1_ATTN_APK][ht] = Fp::zero();
                    tables[T1_ATTN_BPK][ht] = Fp::zero();
                    dpk0[ht] = Fp::zero();
                    dpk1[ht] = Fp::zero();
                }
            }
        }
    }

    // --- Pre-Challenge Multiplicity Columns ---
    for (uint32_t u = 0; u < tier.B_emb_max; ++u) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t we = bus.wid_emb[static_cast<size_t>(u) * T + t];
            const uint32_t rt = bus.r_tok[t];
            tables[T1_M_EMB][static_cast<size_t>(we) * D + rt] += Fp::one();
        }
    }
    for (uint32_t i = 0; i < tier.I_mm; ++i) {
        tables[T1_M_LIN_SRC_X][model.src_X[i]] += Fp::one();
        tables[T1_M_LIN_WID][model.wid[i]] += Fp::one();
        tables[T1_M_LIN_SLOT][model.acc_slot[i]] += Fp::one();
    }
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        tables[T1_M_NORM_GRP][model.grp_id[u]] += Fp::one();
    }
    for (uint32_t u = 0; u < tier.N_lin; ++u) tables[T1_M_BUS_READS][model.src_res[u]] += Fp::one();
    for (uint32_t u = 0; u < tier.B_norm; ++u) tables[T1_M_BUS_READS][model.src_norm[u]] += Fp::one();
    for (uint32_t u = 0; u < tier.B_rope; ++u) tables[T1_M_BUS_READS][model.src_rope[u]] += Fp::one();
    for (uint32_t u = 0; u < tier.B_swiglu; ++u) {
        tables[T1_M_BUS_READS][model.src_gate[u]] += Fp::one();
        tables[T1_M_BUS_READS][model.src_up[u]] += Fp::one();
    }
    for (uint32_t h = 0; h < tier.B_attn; ++h) {
        tables[T1_M_BUS_READS][model.src_Q[h]] += Fp::one();
        tables[T1_M_BUS_READS][model.src_K[h]] += Fp::one();
        tables[T1_M_BUS_READS][model.src_V[h]] += Fp::one();
    }

    // Batched range/LUT histograms across all packed chunks (including zero-padded tails!)
    auto build_hist = [&](uint32_t chunk_base, size_t n_chunks, uint32_t n_bins, uint32_t mult_tid) {
        std::vector<uint64_t> counts(n_bins, 0ULL);
        for (size_t c = 0; c < n_chunks; ++c) {
            accumulate_hist_fp(tables[chunk_base + static_cast<uint32_t>(c)], n_bins, counts, prefer_cuda);
        }
        for (uint32_t b = 0; b < n_bins; ++b) {
            tables[mult_tid][b] = Fp(counts[b]);
        }
    };
    build_hist(plan.t1_u16_base, plan.u16_plan.num_chunks(), T_U16_SIZE, T1_M_U16);
    build_hist(plan.t1_u12_base, plan.u12_plan.num_chunks(), T_U12_SIZE, T1_M_U12);
    build_hist(plan.t1_u8_base, plan.u8_plan.num_chunks(), 256U, T1_M_U8);
    build_hist(plan.t1_fn_idx_base, plan.fn_plan.num_chunks(), T_FN_TOTAL_SIZE, T1_M_FN);

    std::vector<std::span<const Fp>> spans(plan.t1_total_tables);
    for (uint32_t id = 0; id < plan.t1_total_tables; ++id) {
        spans[id] = tables[id];
    }

    out.tree1 = JointMasterTree::commit_fp(plan.tree1_layout, online_prf_seed, spans, prefer_cuda);
    return out;
}

// ============================================================================
// 7. Round-1 & Round-2 Challenge Bundle + Tree 2 & Tree 3 Commitments
// ============================================================================

struct OnlineRoundChallenges {
    // Round 1 (squeezed AFTER Tree 1 root absorbed)
    std::vector<ExtField> alpha_x0_t;
    std::vector<ExtField> alpha_x0_c;
    std::vector<ExtField> alpha_emb_c;
    std::vector<ExtField> alpha_bv;
    std::vector<ExtField> alpha_lc;
    std::vector<ExtField> alpha_mm_t;
    std::vector<ExtField> alpha_mm_c;
    std::vector<ExtField> rho_u;
    std::vector<ExtField> alpha_norm_t;
    std::vector<ExtField> rho_g;
    std::vector<ExtField> alpha_av_c;
    std::vector<ExtField> zeta_t;
    std::vector<ExtField> zeta_c;

    // Round 2 (squeezed AFTER Tree 2 root absorbed)
    std::vector<ExtField> tau_i;
    std::vector<ExtField> alpha_mm_k;

    static OnlineRoundChallenges squeeze_round1(const TierConfig& tier,
                                                const TokenizerDims& tok_dims,
                                                const SessionDims& sdims,
                                                Transcript& tr) {
        OnlineRoundChallenges ch;
        const uint32_t l_D = log2_exact_u64(tier.D);
        const uint32_t l_T = log2_exact_u64(sdims.T);
        ch.alpha_x0_t = tr.squeeze_ext_vec("onl/r1/x0_t", l_T);
        ch.alpha_x0_c = tr.squeeze_ext_vec("onl/r1/x0_c", l_D);
        ch.alpha_emb_c = tr.squeeze_ext_vec("onl/r1/emb_c", l_D);
        ch.alpha_bv = tr.squeeze_ext_vec("onl/r1/bv", log2_exact_u64(tok_dims.B_V));
        ch.alpha_lc = tr.squeeze_ext_vec("onl/r1/lc", l_D);
        ch.alpha_mm_t = tr.squeeze_ext_vec("onl/r1/mm_t", l_T);
        ch.alpha_mm_c = tr.squeeze_ext_vec("onl/r1/mm_c", l_D);
        ch.rho_u = tr.squeeze_ext_vec("onl/r1/rho_u", log2_exact_u64(tier.N_lin));
        ch.alpha_norm_t = tr.squeeze_ext_vec("onl/r1/norm_t", l_T);
        ch.rho_g = tr.squeeze_ext_vec("onl/r1/rho_g", log2_exact_u64(tier.G_norm));
        ch.alpha_av_c = tr.squeeze_ext_vec("onl/r1/av_c", l_D);
        ch.zeta_t = tr.squeeze_ext_vec("onl/r1/zeta_t", l_T);
        ch.zeta_c = tr.squeeze_ext_vec("onl/r1/zeta_c", l_D);
        return ch;
    }

    void squeeze_round2(const TierConfig& tier, Transcript& tr) {
        tau_i = tr.squeeze_ext_vec("onl/r2/tau_i", log2_exact_u64(tier.I_mm));
        alpha_mm_k = tr.squeeze_ext_vec("onl/r2/mm_k", log2_exact_u64(tier.D));
    }
};

struct Tree2And3BuildOutput {
    JointMasterTree tree2;
    JointMasterTree tree3;
};

Tree2And3BuildOutput build_and_commit_tree2_and_tree3(const StaticModelBundle& model,
                                                      const TokenizerSpec& tok,
                                                      const BatchWitnessBus& bus,
                                                      std::span<const int32_t> z_logit_k_i32,
                                                      const OnlinePoolPlan& plan,
                                                      OnlineRoundChallenges& ch,
                                                      const Seed256& online_prf_seed,
                                                      ProverPcsSession& pcs,
                                                      Transcript& tr,
                                                      bool prefer_cuda) {
    const auto& tier = model.tier;
    const uint32_t D = tier.D;
    const uint32_t T = bus.T;
    const uint32_t K_pad = bus.K_pad;

    // Derive domain-separated sub-seeds for Tree 2 & Tree 3 via BLAKE2b-256 KDF
    const Seed256 seed2 = derive_online_tree_seed(online_prf_seed, "AZKP_ONL_TREE2_V1");
    const Seed256 seed3 = derive_online_tree_seed(online_prf_seed, "AZKP_ONL_TREE3_V1");

    const auto eq_emb_c = build_eq_table_local(ch.alpha_emb_c);
    const auto eq_bv = build_eq_table_local(ch.alpha_bv);
    const auto eq_lc = build_eq_table_local(ch.alpha_lc);
    const auto eq_mm_t = build_eq_table_local(ch.alpha_mm_t);
    const auto eq_mm_c = build_eq_table_local(ch.alpha_mm_c);
    const auto eq_rho_u = build_eq_table_local(ch.rho_u);
    const auto eq_norm_t = build_eq_table_local(ch.alpha_norm_t);
    const auto eq_rho_g = build_eq_table_local(ch.rho_g);
    const auto eq_av_c = build_eq_table_local(ch.alpha_av_c);
    const auto eq_zeta_t = build_eq_table_local(ch.zeta_t);
    const auto eq_zeta_c = build_eq_table_local(ch.zeta_c);

    std::vector<std::vector<ExtField>> t2(NUM_TREE2_TABLES);

    // Step 1 folds
    t2[T2_W_STAR_EMB] = fold_w_packed_1axis(model, ch.alpha_emb_c, prefer_cuda);
    t2[T2_Y_STAR_EMB] = fold_i32_c(bus.Y_emb, tier.B_emb_max, T, D, eq_emb_c, prefer_cuda);
    t2[T2_Z_LOGIT_K_FOLD] = fold_i32_bc(z_logit_k_i32, K_pad, tok.B_V, D, eq_bv, eq_lc, prefer_cuda);

    // X_logit_t_fold[t] = sum_{b_v, c} eq(alpha_bv, b_v)*eq(alpha_lc, c)*X[S_cap - B_V + b_v, t, c]
    t2[T2_X_LOGIT_T_FOLD].assign(T, ExtField::zero());
    {
        const uint32_t s_base = tier.S_cap - tok.B_V;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (T >= 16U)
#endif
        for (int64_t t_i = 0; t_i < static_cast<int64_t>(T); ++t_i) {
            const uint32_t t = static_cast<uint32_t>(t_i);
            ExtField acc_t = ExtField::zero();
            for (uint32_t b = 0; b < tok.B_V; ++b) {
                const int32_t* x_row = bus.X.data() + (static_cast<size_t>(s_base + b) * T + t) * D;
                ExtField acc_b = ExtField::zero();
                for (uint32_t c = 0; c < D; ++c) {
                    if (x_row[c] != 0) acc_b += eq_lc[c] * Fp::from_signed(x_row[c]);
                }
                acc_t += eq_bv[b] * acc_b;
            }
            t2[T2_X_LOGIT_T_FOLD][t] = acc_t;
        }
    }

    // Step 2 LinearPool Round-1 tables
    t2[T2_A_ACC] = fold_i64_bc(bus.Acc_lin, tier.N_lin, T, D, eq_mm_t, eq_mm_c, prefer_cuda);
    {
        auto x_bar_tmp = fold_i32_b(bus.X, tier.S_cap, T, D, eq_mm_t, prefer_cuda);
        t2[T2_U_BAR].resize(static_cast<size_t>(tier.I_mm) * D);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
            const uint32_t sx = model.src_X[static_cast<size_t>(i)];
            std::memcpy(t2[T2_U_BAR].data() + static_cast<size_t>(i) * D,
                        x_bar_tmp.data() + static_cast<size_t>(sx) * D,
                        static_cast<size_t>(D) * sizeof(ExtField));
        }
    }
    {
        auto w_bar_tmp = fold_w_packed_1axis(model, ch.alpha_mm_c, prefer_cuda);
        t2[T2_W_BAR].resize(static_cast<size_t>(tier.I_mm) * D);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
            const uint32_t w = model.wid[static_cast<size_t>(i)];
            std::memcpy(t2[T2_W_BAR].data() + static_cast<size_t>(i) * D,
                        w_bar_tmp.data() + static_cast<size_t>(w) * D,
                        static_cast<size_t>(D) * sizeof(ExtField));
        }
    }
    t2[T2_P_MM].resize(tier.I_mm);
    t2[T2_G_SLOT].resize(tier.I_mm);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const ExtField* ub = t2[T2_U_BAR].data() + ui * D;
        const ExtField* wb = t2[T2_W_BAR].data() + ui * D;
        ExtField dot = ExtField::zero();
        for (uint32_t k = 0; k < D; ++k) dot += ub[k] * wb[k];
        t2[T2_P_MM][ui] = dot;
        t2[T2_G_SLOT][ui] = eq_rho_u[model.acc_slot[ui]];
    }

    // Step 3 RMSNorm Round-1 tables
    t2[T2_SP_BAR] = fold_u64_b(bus.sigma_part, tier.B_norm, T, eq_norm_t);
    t2[T2_SIG_BAR] = fold_u64_b(bus.Sigma_grp, tier.G_norm, T, eq_norm_t);
    t2[T2_G_GRP].resize(tier.B_norm);
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        t2[T2_G_GRP][u] = eq_rho_g[model.grp_id[u]];
    }

    // Step 4 Attention Round-1 tables
    t2[T2_A_STAR_ATTN] = fold_i64_c(bus.Acc_attn, tier.B_attn, T, D, eq_av_c);
    t2[T2_V_STAR_ATTN] = fold_i32_c(bus.V_attn, tier.B_attn, T, D, eq_av_c, prefer_cuda);

    // Step 5 BusWiring 1D fingerprints
    t2[T2_D_BUS] = fold_i32_bc(bus.X, tier.S_cap, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_RES_LIN] = fold_i32_bc(bus.Res_lin, tier.N_lin, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_U_NORM] = fold_i32_bc(bus.U_norm, tier.B_norm, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_U_ROPE] = fold_i32_bc(bus.U_rope, tier.B_rope, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_U_GATE] = fold_i32_bc(bus.U_gate, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_V_UP] = fold_i32_bc(bus.V_up, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_Q_ATTN] = fold_i32_bc(bus.Q_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_K_ATTN] = fold_i32_bc(bus.K_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_RD_V_ATTN] = fold_i32_bc(bus.V_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);

    t2[T2_WR_Y_EMB] = fold_i32_bc(bus.Y_emb, tier.B_emb_max, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_LIN] = fold_i32_bc(bus.Y_lin, tier.N_lin, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_NORM] = fold_i32_bc(bus.Y_norm, tier.B_norm, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_ROPE] = fold_i32_bc(bus.Y_rope, tier.B_rope, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_SWIGLU] = fold_i32_bc(bus.Y_swiglu, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_O_ATTN] = fold_i32_bc(bus.O_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);

    Tree2And3BuildOutput out;
    {
        std::vector<std::span<const ExtField>> t2_spans(NUM_TREE2_TABLES);
        for (uint32_t i = 0; i < NUM_TREE2_TABLES; ++i) t2_spans[i] = t2[i];
        out.tree2 = JointMasterTree::commit_ext(plan.tree2_layout, seed2, t2_spans, prefer_cuda);
    }

    // Register & absorb Tree 2 BEFORE squeezing Round-2 challenges (tau_i, alpha_mm_k)!
    const uint32_t tid2 = pcs.register_tree(&out.tree2, &tr);
    ARCHZKP_CHECK(tid2 == 2U);
    ch.squeeze_round2(tier, tr);

    // Build tiny 1D Tree 3 (NO W_bar, NO X_bar: single-pass 2-axis folds directly from X and W!)
    const auto eq_mm_k = build_eq_table_local(ch.alpha_mm_k);
    std::vector<std::vector<ExtField>> t3(NUM_TREE3_TABLES);
    t3[T3_U_TILDE] = fold_ext_b(t2[T2_U_BAR], tier.I_mm, D, eq_mm_k, prefer_cuda);
    t3[T3_W_TILDE] = fold_ext_b(t2[T2_W_BAR], tier.I_mm, D, eq_mm_k, prefer_cuda);
    t3[T3_X_TILDE] = fold_i32_bc(bus.X, tier.S_cap, T, D, eq_mm_t, eq_mm_k, prefer_cuda);
    t3[T3_WB_TILDE] = fold_w_packed_2axis(model, ch.alpha_mm_k, ch.alpha_mm_c, prefer_cuda);

    std::vector<std::span<const ExtField>> t3_spans(NUM_TREE3_TABLES);
    for (uint32_t i = 0; i < NUM_TREE3_TABLES; ++i) t3_spans[i] = t3[i];
    out.tree3 = JointMasterTree::commit_ext(plan.tree3_layout, seed3, t3_spans, prefer_cuda);

    const uint32_t tid3 = pcs.register_tree(&out.tree3, &tr);
    ARCHZKP_CHECK(tid3 == 3U);
    return out;
}

// ============================================================================
// 8. Shared Prover/Verifier Constraints Engine (100% Lockstep Transcript & Claims!)
// ============================================================================

template <bool IsProver, typename PcsSession>
void run_online_constraints(const TierConfig& tier,
                            const TokenizerSpec& tok,
                            const SessionDims& sdims,
                            const OnlinePoolPlan& plan,
                            const OnlineRoundChallenges& ch,
                            const std::vector<uint32_t>& prompt,
                            const std::vector<uint32_t>& response,
                            PcsSession& pcs,
                            Transcript& tr,
                            OnlinePoolsProof& proof_inout,
                            const JointMasterTree* tree1_opt,
                            const JointMasterTree* tree2_opt,
                            const BatchWitnessBus* bus_opt) {
    const uint32_t D = tier.D;
    const uint32_t Dh = D / 2U;
    const uint32_t T = sdims.T;
    const uint32_t Th = T / 2U;
    const uint32_t K_pad = sdims.K_pad;
    const uint32_t P_len = static_cast<uint32_t>(prompt.size());
    const uint32_t R_len = static_cast<uint32_t>(response.size());
    const uint32_t V_pad = tok.V_pad;

    const Fp fp_16 = Fp::from_raw_unchecked(kShift16);
    const Fp fp_23 = Fp::from_raw_unchecked(kShift23);
    const Fp fp_23m1 = Fp::from_raw_unchecked(kShift23 - 1ULL);
    const Fp fp_24p1 = Fp::from_raw_unchecked(kShift24 + 1ULL);
    const Fp fp_32 = Fp::from_raw_unchecked(kShift32);
    const Fp fp_47 = Fp::from_raw_unchecked(kShift47);
    const Fp fp_2048 = Fp::from_raw_unchecked(2048ULL);
    const Fp fp_4096 = Fp::from_raw_unchecked(4096ULL);
    const Fp fp_131071 = Fp::from_raw_unchecked(131071ULL);
    const Fp fp_exp_off = Fp::from_raw_unchecked(T_FN_EXP18_OFFSET);
    const Fp fp_cos_off = Fp::from_raw_unchecked(T_FN_COS_OFFSET);
    const Fp fp_sin_off = Fp::from_raw_unchecked(T_FN_SIN_OFFSET);
    const ExtField ext_one = ExtField::one();
    const ExtField ext_two(Fp::from_raw_unchecked(2ULL));
    const ExtField ext_16(fp_16);
    const ExtField ext_23(fp_23);

    // Public token quotient & remainder vectors (length T)
    std::vector<Fp> q_tok_fp(T), r_tok_fp(T);
    {
        const uint32_t x0 = prompt[0];
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t tk = x0;
            if (t < P_len) {
                tk = prompt[t];
            } else if (t - P_len + 1U < R_len) {
                tk = response[t - P_len];
            }
            q_tok_fp[t] = Fp::from_raw_unchecked(tk / D);
            r_tok_fp[t] = Fp::from_raw_unchecked(tk % D);
        }
    }

    // Helpers to bind virtual packed range/LUT slices at ZeroCheck endpoints
    auto bind_u16 = [&](const HiddenScalarRef& href, U16SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u16_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u16_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        pcs.add_claim(std::move(lf));
    };
    auto bind_u12 = [&](const HiddenScalarRef& href, U12SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u12_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u12_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        pcs.add_claim(std::move(lf));
    };
    auto bind_u8 = [&](const HiddenScalarRef& href, U8SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u8_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u8_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        pcs.add_claim(std::move(lf));
    };
    auto bind_fn_idx = [&](const HiddenScalarRef& href, FnSliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.fn_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_fn_idx_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        pcs.add_claim(std::move(lf));
    };
    auto bind_fn_val = [&](const HiddenScalarRef& href, FnSliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.fn_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_fn_val_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        pcs.add_claim(std::move(lf));
    };

    auto get_u16_ext = [&](U16SliceId sid) -> std::vector<ExtField> {
        if constexpr (IsProver) {
            const auto& pl = plan.u16_plan.slice(sid);
            return extract_t1_slice_ext(*tree1_opt, plan.t1_u16_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u12_ext = [&](U12SliceId sid) -> std::vector<ExtField> {
        if constexpr (IsProver) {
            const auto& pl = plan.u12_plan.slice(sid);
            return extract_t1_slice_ext(*tree1_opt, plan.t1_u12_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u8_ext = [&](U8SliceId sid) -> std::vector<ExtField> {
        if constexpr (IsProver) {
            const auto& pl = plan.u8_plan.slice(sid);
            return extract_t1_slice_ext(*tree1_opt, plan.t1_u8_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_fn_idx_ext = [&](FnSliceId sid) -> std::vector<ExtField> {
        if constexpr (IsProver) {
            const auto& pl = plan.fn_plan.slice(sid);
            return extract_t1_slice_ext(*tree1_opt, plan.t1_fn_idx_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_fn_val_ext = [&](FnSliceId sid) -> std::vector<ExtField> {
        if constexpr (IsProver) {
            const auto& pl = plan.fn_plan.slice(sid);
            return extract_t1_slice_ext(*tree1_opt, plan.t1_fn_val_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };

    auto run_zc = [&](size_t zc_idx,
                      std::string_view stmt_id,
                      ZeroCheckMode mode,
                      std::span<const uint32_t> shp,
                      std::span<const PcsColRef> priv_cols,
                      std::span<const PublicCol> pub_cols,
                      const PointwisePolyCallback& poly,
                      const LinearForm* start_form = nullptr,
                      std::span<const ExtField> tau_given = {},
                      std::span<const VirtualExtColData> virt_data = {}) -> ZeroCheckOutput {
        if constexpr (IsProver) {
            auto [zp, zout] = prove_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, pcs, tr, start_form, tau_given, virt_data);
            proof_inout.zc_proofs[zc_idx] = std::move(zp);
            return std::move(zout);
        } else {
            (void)virt_data;
            return verify_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, proof_inout.zc_proofs[zc_idx],
                pcs, tr, start_form, tau_given);
        }
    };

    auto run_logup = [&](size_t lu_idx,
                         std::string_view stmt_id,
                         std::span<const LogUpQuerySpec> queries,
                         const LogUpTableSpec& table) {
        if constexpr (IsProver) {
            proof_inout.logup_proofs[lu_idx] = prove_logup_gkr(stmt_id, queries, table, pcs, tr);
        } else {
            verify_logup_gkr(stmt_id, queries, table, proof_inout.logup_proofs[lu_idx], pcs, tr);
        }
    };

    auto run_auth_fold = [&](std::string_view stmt_id,
                             const PcsColRef& src_ref,
                             const PcsColRef& folded_ref,
                             std::span<const uint32_t> full_shape,
                             std::span<const uint32_t> fold_axes,
                             std::span<const ExtField> alpha_fold) {
        if constexpr (IsProver) {
            prove_auth_fold(stmt_id, src_ref, folded_ref, full_shape, fold_axes, alpha_fold, pcs, tr);
        } else {
            verify_auth_fold(stmt_id, src_ref, folded_ref, full_shape, fold_axes, alpha_fold, pcs, tr);
        }
    };

    // Helper for virtual int24 write-port BusWiring fold claim (0 wire bytes!)
    auto verify_virtual_write_fold = [&](std::string_view lbl,
                                         uint32_t wr_t2_id,
                                         uint32_t outer_dim,
                                         U16SliceId lo_sid,
                                         U8SliceId hi_sid) {
        const auto tau_u = tr.squeeze_ext_vec(std::string(lbl) + "/tau", log2_exact_u64(outer_dim));
        const std::array<std::vector<ExtField>, 3> ax_pts = {tau_u, ch.zeta_t, ch.zeta_c};
        const auto full_pt = join_axis_points(ax_pts);
        const auto& pl_lo = plan.u16_plan.slice(lo_sid);
        const auto& pl_hi = plan.u8_plan.slice(hi_sid);
        LinearForm lf;
        lf.add_table_eval(2U, wr_t2_id, tau_u, ext_one);
        lf.add_table_eval(1U, plan.t1_u16_base + pl_lo.chunk_idx, pl_lo.extend_point(full_pt), -ext_one);
        lf.add_table_eval(1U, plan.t1_u8_base + pl_hi.chunk_idx, pl_hi.extend_point(full_pt), -ext_16);
        lf.add_const(ext_23);
        pcs.add_claim(std::move(lf));
    };

    // Precompute tiny 2D I_le(a, b) virtual vector on Prover (size Th * T)
    std::vector<ExtField> i_le_ext;
    if constexpr (IsProver) {
        i_le_ext.resize(static_cast<size_t>(Th) * T, ExtField::zero());
        for (uint32_t a = 0; a < Th; ++a) {
            for (uint32_t b = 0; b <= a; ++b) {
                i_le_ext[static_cast<size_t>(a) * T + b] = ExtField::one();
            }
        }
    }

    // ------------------------------------------------------------------------
    // A. Step 1: X[0] == 0, EmbedPool, Output-Only K_pad Greedy & Logit Link
    // ------------------------------------------------------------------------
    {
        const std::vector<ExtField> zero_s(log2_exact_u64(tier.S_cap), ExtField::zero());
        const std::array<std::vector<ExtField>, 3> ax = {zero_s, ch.alpha_x0_t, ch.alpha_x0_c};
        pcs.add_open_public_claim(1U, T1_X, join_axis_points(ax), ExtField::zero());
    }

    // AuthFolds for Step 1
    {
        const std::array<uint32_t, 3> shp_w = {tier.R_cap, D, D};
        const std::array<uint32_t, 1> fa_c = {2U};
        run_auth_fold("s1/fold_w_emb",
                      mk_ref("W", 0, ST_W, {tier.R_cap, D, D}),
                      mk_ref("w_star_emb", 2, T2_W_STAR_EMB, {tier.R_cap, D}, {}, true),
                      shp_w, fa_c, ch.alpha_emb_c);

        const std::array<uint32_t, 3> shp_ye = {tier.B_emb_max, T, D};
        run_auth_fold("s1/fold_y_emb",
                      mk_ref("Y_emb", 1, T1_Y_EMB, {tier.B_emb_max, T, D}),
                      mk_ref("y_star_emb", 2, T2_Y_STAR_EMB, {tier.B_emb_max, T}, {}, true),
                      shp_ye, fa_c, ch.alpha_emb_c);

        const std::array<uint32_t, 3> shp_zk = {K_pad, tok.B_V, D};
        const std::array<uint32_t, 2> fa_12 = {1U, 2U};
        const std::array<std::vector<ExtField>, 2> a_bvc = {ch.alpha_bv, ch.alpha_lc};
        run_auth_fold("s1/fold_z_logit_k",
                      mk_ref("Z_logit_k", 1, T1_Z_LOGIT_K, {K_pad, tok.B_V, D}),
                      mk_ref("z_logit_k_fold", 2, T2_Z_LOGIT_K_FOLD, {K_pad}, {}, true),
                      shp_zk, fa_12, join_axis_points(a_bvc));

        // X[S_cap - B_V .. S_cap - 1] folded along {0, 2} at s_pt = [alpha_bv, 1..1], alpha_lc
        std::vector<ExtField> s_logit_pt = ch.alpha_bv;
        const uint32_t hi_bits = log2_exact_u64(tier.S_cap) - log2_exact_u64(tok.B_V);
        for (uint32_t b = 0; b < hi_bits; ++b) s_logit_pt.push_back(ExtField::one());
        const std::array<uint32_t, 3> shp_x = {tier.S_cap, T, D};
        const std::array<uint32_t, 2> fa_02 = {0U, 2U};
        const std::array<std::vector<ExtField>, 2> a_slc = {s_logit_pt, ch.alpha_lc};
        run_auth_fold("s1/fold_x_logit_t",
                      mk_ref("X", 1, T1_X, {tier.S_cap, T, D}),
                      mk_ref("x_logit_t_fold", 2, T2_X_LOGIT_T_FOLD, {T}, {}, true),
                      shp_x, fa_02, join_axis_points(a_slc));
    }

    // ZC[0]: s1/wid_emb
    {
        const std::vector<uint32_t> shp = {tier.B_emb_max, T};
        const std::array<PcsColRef, 3> priv = {
            mk_ref("wid_emb", 1, T1_WID_EMB, shp),
            mk_ref("emb_base", 0, ST_EMB_BASE, shp, {0U}),
            mk_ref("is_real_emb", 0, ST_IS_REAL_EMB, shp, {0U}),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::explicit_fp("q_tok", shp, q_tok_fp, {1U})};
        PointwisePolyCallback poly;
        poly.degree = 1U;
        poly.priv_degree = 1U;
        poly.eval_fp = [](const Fp* p, const Fp* b) -> Fp { return p[0] - p[1] - p[2] * b[0]; };
        poly.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return p[0] - p[1] - p[2] * b[0]; };
        run_zc(0, "s1/wid_emb", ZeroCheckMode::POINTWISE, shp, priv, pub, poly);
    }

    // ZC[1] & ZC[2]: Output-Only K_pad Logit Link Bridge (Z_logit_k <-> X[S_cap - B_V..])
    {
        const ExtField beta = tr.squeeze_ext("s1/logit_link_beta");
        std::vector<ExtField> wk_ext(K_pad, ExtField::zero());
        std::vector<ExtField> wt_ext(T, ExtField::zero());
        ExtField bp = ExtField::one();
        for (uint32_t k = 0; k < R_len; ++k) {
            wk_ext[k] = bp;
            wt_ext[P_len - 1U + k] = bp;
            bp *= beta;
        }

        HiddenScalarRef bridge_ref;
        if constexpr (IsProver) {
            const auto zk_v = tree2_opt->extract_table_ext(T2_Z_LOGIT_K_FOLD);
            ExtField s_br = ExtField::zero();
            for (uint32_t k = 0; k < R_len; ++k) s_br += wk_ext[k] * zk_v[k];
            bridge_ref = pcs.mask_scalar(s_br);
            proof_inout.s_logit_bridge_shown = bridge_ref.shown;
        } else {
            const uint32_t sl = pcs.alloc_mask_slots(1);
            bridge_ref = HiddenScalarRef{sl, proof_inout.s_logit_bridge_shown, ExtField::one()};
        }
        tr.absorb_ext("s1/logit_bridge_shown", bridge_ref.shown);
        LinearForm br_form;
        br_form.add_hidden(bridge_ref, ext_one);

        PointwisePolyCallback prod_poly;
        prod_poly.degree = 2U;
        prod_poly.priv_degree = 2U;
        prod_poly.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] * p[1]; };

        // ZC[1]: LHS over K_pad
        {
            const std::vector<uint32_t> shp = {K_pad};
            const std::array<PcsColRef, 2> priv = {
                mk_ref("z_logit_k_fold", 2, T2_Z_LOGIT_K_FOLD, shp, {}, true),
                mk_virt_ref("v_wk", shp),
            };
            const std::array<VirtualExtColData, 1> vd = {VirtualExtColData{wk_ext}};
            const auto zout = run_zc(1, "s1/logit_br_lhs", ZeroCheckMode::SUM, shp, priv, {}, prod_poly, &br_form, {}, vd);
            ExtField wk_at_r = ExtField::zero();
            bp = ExtField::one();
            for (uint32_t k = 0; k < R_len; ++k) {
                wk_at_r += eq_at_index(zout.endpoint, k) * bp;
                bp *= beta;
            }
            LinearForm lf;
            lf.add_hidden(zout.end_refs[1], ext_one);
            lf.add_const(-wk_at_r);
            pcs.add_claim(std::move(lf));
        }
        // ZC[2]: RHS over T
        {
            const std::vector<uint32_t> shp = {T};
            const std::array<PcsColRef, 2> priv = {
                mk_ref("x_logit_t_fold", 2, T2_X_LOGIT_T_FOLD, shp, {}, true),
                mk_virt_ref("v_wt", shp),
            };
            const std::array<VirtualExtColData, 1> vd = {VirtualExtColData{wt_ext}};
            const auto zout = run_zc(2, "s1/logit_br_rhs", ZeroCheckMode::SUM, shp, priv, {}, prod_poly, &br_form, {}, vd);
            ExtField wt_at_r = ExtField::zero();
            bp = ExtField::one();
            for (uint32_t k = 0; k < R_len; ++k) {
                wt_at_r += eq_at_index(zout.endpoint, P_len - 1U + k) * bp;
                bp *= beta;
            }
            LinearForm lf;
            lf.add_hidden(zout.end_refs[1], ext_one);
            lf.add_const(-wt_at_r);
            pcs.add_claim(std::move(lf));
        }
    }

    // ZC[3]: s1/greedy_pw over Output-Only (K_pad, V_pad)
    {
        const ExtField eta = tr.squeeze_ext("s1/greedy_eta");
        const std::vector<uint32_t> shp = {K_pad, V_pad};
        const std::array<PcsColRef, 7> priv = {
            mk_ref("Z_logit_k", 1, T1_Z_LOGIT_K, shp),
            mk_ref("z_star_k", 1, T1_Z_STAR_K, shp, {0U}),
            mk_virt_ref("dg_l0", shp),
            mk_virt_ref("dg_l1", shp),
            mk_virt_ref("v_iwin", shp),
            mk_virt_ref("v_mchk", shp),
            mk_virt_ref("v_mchk_tie", shp),
        };
        std::vector<ExtField> dg0_v, dg1_v, iwin_v, mchk_v, mchktie_v;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            dg0_v = get_u16_ext(U16_GREEDY_DG_L0);
            dg1_v = get_u8_ext(U8_GREEDY_DG_L1);
            const size_t kv = static_cast<size_t>(K_pad) * V_pad;
            iwin_v.assign(kv, ExtField::zero());
            mchk_v.assign(kv, ExtField::zero());
            mchktie_v.assign(kv, ExtField::zero());
            for (uint32_t k = 0; k < R_len; ++k) {
                const uint32_t wk = response[k];
                iwin_v[static_cast<size_t>(k) * V_pad + wk] = ExtField::one();
                for (uint32_t v = 0; v < V_pad; ++v) {
                    if (tok.valid_vocab[v] == 1U) {
                        mchk_v[static_cast<size_t>(k) * V_pad + v] = ExtField::one();
                        if (v < wk) {
                            mchktie_v[static_cast<size_t>(k) * V_pad + v] = ExtField::one();
                        }
                    }
                }
            }
            vd = {VirtualExtColData{dg0_v}, VirtualExtColData{dg1_v}, VirtualExtColData{iwin_v},
                  VirtualExtColData{mchk_v}, VirtualExtColData{mchktie_v}};
        }
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [eta, ext_16](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField diff = p[1] - p[0];  // z_star - Z_logit
            const ExtField r0 = p[4] * diff;
            const ExtField dg = p[2] + ext_16 * p[3];
            const ExtField r1 = dg - p[5] * diff + p[6];
            return r0 + eta * r1;
        };
        const auto zout = run_zc(3, "s1/greedy_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[2], U16_GREEDY_DG_L0, zout.endpoint);
        bind_u8(zout.end_refs[3], U8_GREEDY_DG_L1, zout.endpoint);

        // O(R_len + V_pad) Verifier MLEs for I_win, M_chk, M_chk_I_tie
        const auto ax_pts = split_axis_points(zout.endpoint, shp);
        const auto eq_k = build_eq_table_local(ax_pts[0]);
        const auto eq_v = build_eq_table_local(ax_pts[1]);
        std::vector<ExtField> pref_v(V_pad + 1U, ExtField::zero());
        for (uint32_t v = 0; v < V_pad; ++v) {
            pref_v[v + 1U] = pref_v[v] + ((tok.valid_vocab[v] == 1U) ? eq_v[v] : ExtField::zero());
        }
        const ExtField sum_valid_v = pref_v[V_pad];
        ExtField sum_k = ExtField::zero();
        ExtField mle_iwin = ExtField::zero();
        ExtField mle_mchktie = ExtField::zero();
        for (uint32_t k = 0; k < R_len; ++k) {
            const uint32_t wk = response[k];
            sum_k += eq_k[k];
            mle_iwin += eq_k[k] * eq_v[wk];
            mle_mchktie += eq_k[k] * pref_v[wk];
        }
        const ExtField mle_mchk = sum_k * sum_valid_v;

        auto bind_const = [&](const HiddenScalarRef& hr, ExtField val) {
            LinearForm lf;
            lf.add_hidden(hr, ext_one);
            lf.add_const(-val);
            pcs.add_claim(std::move(lf));
        };
        bind_const(zout.end_refs[4], mle_iwin);
        bind_const(zout.end_refs[5], mle_mchk);
        bind_const(zout.end_refs[6], mle_mchktie);
    }

    // ------------------------------------------------------------------------
    // B. Step 2: LinearPool (Single-Pass 2-Axis AuthFold, 6-col SRS & 5-col Clamp)
    // ------------------------------------------------------------------------
    {
        const std::array<uint32_t, 2> fa_12 = {1U, 2U};
        const std::array<uint32_t, 1> fa_1 = {1U};

        const std::array<std::vector<ExtField>, 2> a_tc = {ch.alpha_mm_t, ch.alpha_mm_c};
        run_auth_fold("s2/fold_acc",
                      mk_ref("Acc_lin", 1, T1_ACC_LIN, {tier.N_lin, T, D}),
                      mk_ref("a_acc", 2, T2_A_ACC, {tier.N_lin}, {}, true),
                      std::array<uint32_t, 3>{tier.N_lin, T, D}, fa_12, join_axis_points(a_tc));

        run_auth_fold("s2/fold_u_bar",
                      mk_ref("u_bar", 2, T2_U_BAR, {tier.I_mm, D}, {}, true),
                      mk_ref("u_tilde", 3, T3_U_TILDE, {tier.I_mm}, {}, true),
                      std::array<uint32_t, 2>{tier.I_mm, D}, fa_1, ch.alpha_mm_k);

        run_auth_fold("s2/fold_w_bar",
                      mk_ref("w_bar", 2, T2_W_BAR, {tier.I_mm, D}, {}, true),
                      mk_ref("w_tilde", 3, T3_W_TILDE, {tier.I_mm}, {}, true),
                      std::array<uint32_t, 2>{tier.I_mm, D}, fa_1, ch.alpha_mm_k);

        const std::array<std::vector<ExtField>, 2> a_tk = {ch.alpha_mm_t, ch.alpha_mm_k};
        run_auth_fold("s2/fold_x_2axis",
                      mk_ref("X", 1, T1_X, {tier.S_cap, T, D}),
                      mk_ref("x_tilde", 3, T3_X_TILDE, {tier.S_cap}, {}, true),
                      std::array<uint32_t, 3>{tier.S_cap, T, D}, fa_12, join_axis_points(a_tk));

        const std::array<std::vector<ExtField>, 2> a_kc = {ch.alpha_mm_k, ch.alpha_mm_c};
        run_auth_fold("s2/fold_w_2axis",
                      mk_ref("W", 0, ST_W, {tier.R_cap, D, D}),
                      mk_ref("wb_tilde", 3, T3_WB_TILDE, {tier.R_cap}, {}, true),
                      std::array<uint32_t, 3>{tier.R_cap, D, D}, fa_12, join_axis_points(a_kc));
    }

    // ZC[4]: s2/mm_dot
    {
        const std::vector<uint32_t> shp = {tier.I_mm, D};
        const std::array<PcsColRef, 2> priv = {
            mk_ref("u_bar", 2, T2_U_BAR, shp, {}, true),
            mk_ref("w_bar", 2, T2_W_BAR, shp, {}, true),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::eq_point(shp, ch.tau_i, {0U}, "eq_tau_i")};
        LinearForm start_f;
        start_f.add_table_eval(2U, T2_P_MM, ch.tau_i, ext_one);
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return b[0] * p[0] * p[1]; };
        run_zc(4, "s2/mm_dot", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f);
    }

    // ZC[5]: s2/mm_agg
    {
        const std::vector<uint32_t> shp = {tier.I_mm};
        const std::array<PcsColRef, 2> priv = {
            mk_ref("g_slot", 2, T2_G_SLOT, shp, {}, true),
            mk_ref("p_mm", 2, T2_P_MM, shp, {}, true),
        };
        LinearForm start_f;
        start_f.add_table_eval(2U, T2_A_ACC, ch.rho_u, ext_one);
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] * p[1]; };
        run_zc(5, "s2/mm_agg", ZeroCheckMode::SUM, shp, priv, {}, poly, &start_f);
    }

    // Helper for inline SatRoundShift12 relations (degree 3)
    auto eval_srs12 = [ext_one, ext_two, ext_16, ext_23, fp_23m1, fp_32, fp_2048, fp_4096](
                          const ExtField& acc, const ExtField& y_lo, const ExtField& y_hi,
                          const ExtField& r, const ExtField& s, const ExtField& d0,
                          const ExtField& d1, const ExtField& d2) noexcept -> std::array<ExtField, 4> {
        const ExtField y = y_lo + ext_16 * y_hi - ext_23;
        const ExtField d = d0 + ext_16 * d1 + ExtField(fp_32) * d2;
        const ExtField om_s = ext_one - s;
        const ExtField sgn = ext_one - ext_two * s;
        return {
            s * om_s,
            acc + ExtField(fp_2048) - (ExtField(fp_4096) * (y + sgn * d) + r),
            om_s * d * (ExtField(fp_23m1) - y),
            s * d * (y + ext_23),
        };
    };

    // ZC[6]: s2/lin_q_srs
    {
        const ExtField eta = tr.squeeze_ext("s2/lin_q_eta");
        const std::vector<uint32_t> shp = {tier.N_lin, T, D};
        const std::array<PcsColRef, 8> priv = {
            mk_ref("Acc_lin", 1, T1_ACC_LIN, shp),
            mk_ref("lin_q_s", 1, T1_LIN_Q_S, shp),
            mk_virt_ref("q_ylo", shp), mk_virt_ref("q_yhi", shp), mk_virt_ref("q_r", shp),
            mk_virt_ref("q_d0", shp), mk_virt_ref("q_d1", shp), mk_virt_ref("q_d2", shp),
        };
        std::vector<ExtField> v0, v1, v2, v3, v4, v5;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            v0 = get_u16_ext(U16_LIN_Q_YLO);
            v1 = get_u8_ext(U8_LIN_Q_YHI);
            v2 = get_u12_ext(U12_LIN_Q_R);
            v3 = get_u16_ext(U16_LIN_Q_D0);
            v4 = get_u16_ext(U16_LIN_Q_D1);
            v5 = get_u16_ext(U16_LIN_Q_D2);
            vd = {VirtualExtColData{v0}, VirtualExtColData{v1}, VirtualExtColData{v2},
                  VirtualExtColData{v3}, VirtualExtColData{v4}, VirtualExtColData{v5}};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12](const ExtField* p, const ExtField*) -> ExtField {
            const auto rels = eval_srs12(p[0], p[2], p[3], p[4], p[1], p[5], p[6], p[7]);
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(6, "s2/lin_q_srs", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[2], U16_LIN_Q_YLO, zout.endpoint);
        bind_u8(zout.end_refs[3], U8_LIN_Q_YHI, zout.endpoint);
        bind_u12(zout.end_refs[4], U12_LIN_Q_R, zout.endpoint);
        bind_u16(zout.end_refs[5], U16_LIN_Q_D0, zout.endpoint);
        bind_u16(zout.end_refs[6], U16_LIN_Q_D1, zout.endpoint);
        bind_u16(zout.end_refs[7], U16_LIN_Q_D2, zout.endpoint);
    }

    // ZC[7]: s2/lin_y_clp
    {
        const ExtField eta = tr.squeeze_ext("s2/lin_y_eta");
        const std::vector<uint32_t> shp = {tier.N_lin, T, D};
        const std::array<PcsColRef, 10> priv = {
            mk_ref("Res_lin", 1, T1_RES_LIN, shp),
            mk_ref("lin_y_s", 1, T1_LIN_Y_S, shp),
            mk_ref("beta", 0, ST_BETA, shp, {0U, 2U}),
            mk_ref("res_en", 0, ST_RES_EN, shp, {0U}),
            mk_virt_ref("q_ylo", shp), mk_virt_ref("q_yhi", shp),
            mk_virt_ref("y_lo", shp), mk_virt_ref("y_hi", shp),
            mk_virt_ref("y_d0", shp), mk_virt_ref("y_d1", shp),
        };
        std::vector<ExtField> v0, v1, v2, v3, v4, v5;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            v0 = get_u16_ext(U16_LIN_Q_YLO);
            v1 = get_u8_ext(U8_LIN_Q_YHI);
            v2 = get_u16_ext(U16_LIN_Y_LO);
            v3 = get_u8_ext(U8_LIN_Y_HI);
            v4 = get_u16_ext(U16_LIN_Y_D0);
            v5 = get_u16_ext(U16_LIN_Y_D1);
            vd = {VirtualExtColData{v0}, VirtualExtColData{v1}, VirtualExtColData{v2},
                  VirtualExtColData{v3}, VirtualExtColData{v4}, VirtualExtColData{v5}};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_two, ext_16, ext_23, fp_23m1](
                            const ExtField* p, const ExtField*) -> ExtField {
            const ExtField q = p[4] + ext_16 * p[5] - ext_23;
            const ExtField z = q + p[2] + p[3] * p[0];
            const ExtField y = p[6] + ext_16 * p[7] - ext_23;
            const ExtField d = p[8] + ext_16 * p[9];
            const ExtField s = p[1];
            const ExtField om_s = ext_one - s;
            const std::array<ExtField, 4> rels = {
                s * om_s,
                z - (y + (ext_one - ext_two * s) * d),
                om_s * d * (ExtField(fp_23m1) - y),
                s * d * (y + ext_23),
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(7, "s2/lin_y_clp", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[4], U16_LIN_Q_YLO, zout.endpoint);
        bind_u8(zout.end_refs[5], U8_LIN_Q_YHI, zout.endpoint);
        bind_u16(zout.end_refs[6], U16_LIN_Y_LO, zout.endpoint);
        bind_u8(zout.end_refs[7], U8_LIN_Y_HI, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_LIN_Y_D0, zout.endpoint);
        bind_u16(zout.end_refs[9], U16_LIN_Y_D1, zout.endpoint);
    }

    // ------------------------------------------------------------------------
    // C. Step 3: PointwisePool (RMSNorm + LSB-Parity RoPE + SwiGLU)
    // ------------------------------------------------------------------------
    {
        const std::array<uint32_t, 1> fa_1 = {1U};
        run_auth_fold("s3/fold_sp",
                      mk_ref("sigma_part", 1, T1_SIGMA_PART, {tier.B_norm, T}),
                      mk_ref("sp_bar", 2, T2_SP_BAR, {tier.B_norm}, {}, true),
                      std::array<uint32_t, 2>{tier.B_norm, T}, fa_1, ch.alpha_norm_t);
        run_auth_fold("s3/fold_Sig",
                      mk_ref("Sigma_grp", 1, T1_SIGMA_GRP, {tier.G_norm, T}),
                      mk_ref("Sig_bar", 2, T2_SIG_BAR, {tier.G_norm}, {}, true),
                      std::array<uint32_t, 2>{tier.G_norm, T}, fa_1, ch.alpha_norm_t);
    }

    // ZC[8]: s3/norm_sp_sum
    {
        const auto tau_sp = tr.squeeze_ext_vec("s3/tau_sp", log2_exact_u64(static_cast<uint64_t>(tier.B_norm) * T));
        const std::vector<uint32_t> shp = {tier.B_norm, T, D};
        const std::array<PcsColRef, 1> priv = {mk_ref("U_eff", 1, T1_U_EFF, shp)};
        const std::array<PublicCol, 1> pub = {PublicCol::eq_point(shp, tau_sp, {0U, 1U}, "eq_tau_sp")};
        LinearForm start_f;
        start_f.add_table_eval(1U, T1_SIGMA_PART, tau_sp, ext_one);
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return b[0] * p[0] * p[0]; };
        run_zc(8, "s3/norm_sp_sum", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f);
    }

    // ZC[9]: s3/norm_sig_agg
    {
        const std::vector<uint32_t> shp = {tier.B_norm};
        const std::array<PcsColRef, 2> priv = {
            mk_ref("g_grp", 2, T2_G_GRP, shp, {}, true),
            mk_ref("sp_bar", 2, T2_SP_BAR, shp, {}, true),
        };
        LinearForm start_f;
        start_f.add_table_eval(2U, T2_SIG_BAR, ch.rho_g, ext_one);
        start_f.add_table_eval(0U, ST_EPS_SCALED, ch.rho_g, -ext_one);
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] * p[1]; };
        run_zc(9, "s3/norm_sig_agg", ZeroCheckMode::SUM, shp, priv, {}, poly, &start_f);
    }

    // ZC[10]: s3/norm_grp2_pw
    {
        const ExtField eta = tr.squeeze_ext("s3/norm_grp_eta");
        const std::vector<uint32_t> shp = {tier.G_norm, T};
        std::array<PcsColRef, 20> priv = {
            mk_ref("Sigma_grp", 1, T1_SIGMA_GRP, shp),
            mk_ref("b_odd", 1, T1_B_ODD, shp),
            mk_ref("r_inv", 1, T1_NORM_R_INV, shp),
            mk_ref("num_scale", 0, ST_NUM_SCALE, shp, {0U}),
        };
        for (uint32_t k = 0; k < 16U; ++k) {
            priv[4U + k] = mk_virt_ref("ng_l" + std::to_string(k), shp);
        }
        std::array<std::vector<ExtField>, 16> vbufs;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd.reserve(16);
            for (uint32_t k = 0; k < 16U; ++k) {
                vbufs[k] = get_u16_ext(static_cast<U16SliceId>(U16_NORM_SG_L0 + k));
                vd.push_back(VirtualExtColData{vbufs[k]});
            }
        }
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [eta, ext_one, ext_two, ext_16](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField sg = p[4] + ext_16 * p[5];
            const ExtField sgm = p[6] + ext_16 * p[7];
            const ExtField rs = p[8] + ext_16 * p[9];
            const ExtField gs = p[10] + ext_16 * p[11];
            const ExtField hh = p[12] + ext_16 * p[13];
            const ExtField ri = p[14] + ext_16 * p[15];
            const ExtField rm = p[16] + ext_16 * p[17];
            const ExtField gi = p[18] + ext_16 * p[19];
            const std::array<ExtField, 8> rels = {
                p[1] * (ext_one - p[1]),
                sg - ext_one - sgm,
                p[0] - sg * sg - rs,
                ext_two * sg - rs - gs,
                sg - ext_two * hh - p[1],
                p[2] - ri,
                p[3] + hh - p[2] * sg - rm,
                sg - ext_one - rm - gi,
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(10, "s3/norm_grp2_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        for (uint32_t k = 0; k < 16U; ++k) {
            bind_u16(zout.end_refs[4U + k], static_cast<U16SliceId>(U16_NORM_SG_L0 + k), zout.endpoint);
        }
    }

    // ZC[11]: s3/norm_slot3_pw
    {
        const ExtField eta = tr.squeeze_ext("s3/norm_s3_eta");
        const std::vector<uint32_t> shp = {tier.B_norm, T, D};
        const std::array<PcsColRef, 18> priv = {
            mk_ref("U_norm", 1, T1_U_NORM, shp),
            mk_ref("U_eff", 1, T1_U_EFF, shp),
            mk_ref("valid_norm_col", 0, ST_VALID_NORM_COL, shp, {0U, 2U}),
            mk_ref("r_slot", 1, T1_R_SLOT, shp, {0U, 1U}),
            mk_ref("gamma", 0, ST_GAMMA, shp, {0U, 2U}),
            mk_ref("nm_s", 1, T1_NORM_NM_S, shp),
            mk_ref("yn_s", 1, T1_NORM_YN_S, shp),
            mk_virt_ref("nm_ylo", shp), mk_virt_ref("nm_yhi", shp), mk_virt_ref("nm_r", shp),
            mk_virt_ref("nm_d0", shp), mk_virt_ref("nm_d1", shp), mk_virt_ref("nm_d2", shp),
            mk_virt_ref("yn_ylo", shp), mk_virt_ref("yn_yhi", shp), mk_virt_ref("yn_r", shp),
            mk_virt_ref("yn_d0", shp), mk_virt_ref("yn_d1", shp),
        };
        std::array<std::vector<ExtField>, 11> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vb[0] = get_u16_ext(U16_NORM_NM_YLO);
            vb[1] = get_u8_ext(U8_NORM_NM_YHI);
            vb[2] = get_u12_ext(U12_NORM_NM_R);
            vb[3] = get_u16_ext(U16_NORM_NM_D0);
            vb[4] = get_u16_ext(U16_NORM_NM_D1);
            vb[5] = get_u16_ext(U16_NORM_NM_D2);
            vb[6] = get_u16_ext(U16_NORM_YN_YLO);
            vb[7] = get_u8_ext(U8_NORM_YN_YHI);
            vb[8] = get_u12_ext(U12_NORM_YN_R);
            vb[9] = get_u16_ext(U16_NORM_YN_D0);
            vb[10] = get_u16_ext(U16_NORM_YN_D1);
            vd.reserve(11);
            for (size_t k = 0; k < 11; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12, ext_16, ext_23](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField r0 = p[1] - p[2] * p[0];
            const auto r_nm = eval_srs12(p[1] * p[3], p[7], p[8], p[9], p[5], p[10], p[11], p[12]);
            const ExtField n_mid = p[7] + ext_16 * p[8] - ext_23;
            const auto r_yn = eval_srs12(n_mid * p[4], p[13], p[14], p[15], p[6], p[16], p[17], ExtField::zero());
            const std::array<ExtField, 9> rels = {
                r0, r_nm[0], r_nm[1], r_nm[2], r_nm[3], r_yn[0], r_yn[1], r_yn[2], r_yn[3],
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(11, "s3/norm_slot3_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[7], U16_NORM_NM_YLO, zout.endpoint);
        bind_u8(zout.end_refs[8], U8_NORM_NM_YHI, zout.endpoint);
        bind_u12(zout.end_refs[9], U12_NORM_NM_R, zout.endpoint);
        bind_u16(zout.end_refs[10], U16_NORM_NM_D0, zout.endpoint);
        bind_u16(zout.end_refs[11], U16_NORM_NM_D1, zout.endpoint);
        bind_u16(zout.end_refs[12], U16_NORM_NM_D2, zout.endpoint);
        bind_u16(zout.end_refs[13], U16_NORM_YN_YLO, zout.endpoint);
        bind_u8(zout.end_refs[14], U8_NORM_YN_YHI, zout.endpoint);
        bind_u12(zout.end_refs[15], U12_NORM_YN_R, zout.endpoint);
        bind_u16(zout.end_refs[16], U16_NORM_YN_D0, zout.endpoint);
        bind_u16(zout.end_refs[17], U16_NORM_YN_D1, zout.endpoint);
    }

    // ZC[12]: s3/rope_half_pw (LSB-Parity Optimization #11: zero u_even/u_odd/y_even/y_odd tables!)
    {
        const ExtField eta = tr.squeeze_ext("s3/rope_half_eta");
        const std::vector<uint32_t> shp = {tier.B_rope, T, Dh};
        const std::array<PcsColRef, 30> priv = {
            mk_ref("Omega", 0, ST_OMEGA, shp, {0U, 2U}),
            mk_ref("rope_amp", 0, ST_ROPE_AMP, shp, {0U}),
            mk_ref("cr_hi", 1, T1_ROPE_CR_HI, shp),
            mk_ref("sr_hi", 1, T1_ROPE_SR_HI, shp),
            mk_ref("ye_s", 1, T1_ROPE_YE_S, shp),
            mk_ref("yo_s", 1, T1_ROPE_YO_S, shp),
            // 6..11: LSB-parity virtuals
            mk_virt_ref("u_even", shp), mk_virt_ref("u_odd", shp),
            mk_virt_ref("ye_lo", shp), mk_virt_ref("ye_hi", shp),
            mk_virt_ref("yo_lo", shp), mk_virt_ref("yo_hi", shp),
            // 12..29: 18 packed slices
            mk_virt_ref("qrot_lo", shp), mk_virt_ref("qrot_hi", shp),
            mk_virt_ref("phi", shp), mk_virt_ref("lo_rot", shp),
            mk_virt_ref("cr_lo", shp), mk_virt_ref("sr_lo", shp),
            mk_virt_ref("r_crot", shp), mk_virt_ref("r_srot", shp),
            mk_virt_ref("ye_d0", shp), mk_virt_ref("ye_d1", shp), mk_virt_ref("r_ye", shp),
            mk_virt_ref("yo_d0", shp), mk_virt_ref("yo_d1", shp), mk_virt_ref("r_yo", shp),
            mk_virt_ref("cos_idx", shp), mk_virt_ref("c_raw", shp),
            mk_virt_ref("sin_idx", shp), mk_virt_ref("s_raw", shp),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::physical_index(shp, {1U}, "t_idx")};

        std::array<std::vector<ExtField>, 24> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t rh = static_cast<size_t>(tier.B_rope) * T * Dh;
            vb[0].resize(rh);
            vb[1].resize(rh);
            vb[2].resize(rh);
            vb[3].resize(rh);
            vb[4].resize(rh);
            vb[5].resize(rh);
            const auto yr_lo_fp = extract_t1_slice_fp(
                *tree1_opt, plan.t1_u16_base + plan.u16_plan.slice(U16_ROPE_Y_LO).chunk_idx,
                plan.u16_plan.slice(U16_ROPE_Y_LO).offset, plan.u16_plan.slice(U16_ROPE_Y_LO).num_elems);
            const auto yr_hi_fp = extract_t1_slice_fp(
                *tree1_opt, plan.t1_u8_base + plan.u8_plan.slice(U8_ROPE_Y_HI).chunk_idx,
                plan.u8_plan.slice(U8_ROPE_Y_HI).offset, plan.u8_plan.slice(U8_ROPE_Y_HI).num_elems);
            for (size_t i = 0; i < rh; ++i) {
                vb[0][i] = ExtField(Fp::from_signed(bus_opt->U_rope[2 * i]));
                vb[1][i] = ExtField(Fp::from_signed(bus_opt->U_rope[2 * i + 1]));
                vb[2][i] = ExtField(yr_lo_fp[2 * i]);
                vb[3][i] = ExtField(yr_hi_fp[2 * i]);
                vb[4][i] = ExtField(yr_lo_fp[2 * i + 1]);
                vb[5][i] = ExtField(yr_hi_fp[2 * i + 1]);
            }
            vb[6] = get_u16_ext(U16_ROPE_QROT_LO);
            vb[7] = get_u8_ext(U8_ROPE_QROT_HI);
            vb[8] = get_u16_ext(U16_ROPE_PHI);
            vb[9] = get_u16_ext(U16_ROPE_LOROT);
            vb[10] = get_u16_ext(U16_ROPE_CR_LO);
            vb[11] = get_u16_ext(U16_ROPE_SR_LO);
            vb[12] = get_u12_ext(U12_ROPE_R_CROT);
            vb[13] = get_u12_ext(U12_ROPE_R_SROT);
            vb[14] = get_u16_ext(U16_ROPE_YE_D0);
            vb[15] = get_u16_ext(U16_ROPE_YE_D1);
            vb[16] = get_u12_ext(U12_ROPE_R_YE);
            vb[17] = get_u16_ext(U16_ROPE_YO_D0);
            vb[18] = get_u16_ext(U16_ROPE_YO_D1);
            vb[19] = get_u12_ext(U12_ROPE_R_YO);
            vb[20] = get_fn_idx_ext(FN_ROPE_COS);
            vb[21] = get_fn_val_ext(FN_ROPE_COS);
            vb[22] = get_fn_idx_ext(FN_ROPE_SIN);
            vb[23] = get_fn_val_ext(FN_ROPE_SIN);
            vd.reserve(24);
            for (size_t k = 0; k < 24; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12, ext_one, ext_16, fp_32, fp_2048, fp_4096, fp_cos_off, fp_sin_off](
                            const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField qrot = p[12] + ext_16 * p[13];
            const ExtField c_rot = p[16] + ext_16 * p[2] - ext_16;
            const ExtField s_rot = p[17] + ext_16 * p[3] - ext_16;
            const auto r_ye = eval_srs12(p[6] * c_rot - p[7] * s_rot, p[8], p[9], p[22], p[4], p[20], p[21], ExtField::zero());
            const auto r_yo = eval_srs12(p[6] * s_rot + p[7] * c_rot, p[10], p[11], p[25], p[5], p[23], p[24], ExtField::zero());
            const std::array<ExtField, 15> rels = {
                b[0] * p[0] - (ExtField(fp_32) * qrot + ext_16 * p[14] + p[15]),
                p[26] - (ExtField(fp_cos_off) + p[14]),
                p[28] - (ExtField(fp_sin_off) + p[14]),
                p[2] * (ext_one - p[2]),
                p[3] * (ext_one - p[3]),
                p[27] * p[1] + ExtField(fp_2048) - ExtField(fp_4096) * c_rot - p[18],
                p[29] * p[1] + ExtField(fp_2048) - ExtField(fp_4096) * s_rot - p[19],
                r_ye[0], r_ye[1], r_ye[2], r_ye[3],
                r_yo[0], r_yo[1], r_yo[2], r_yo[3],
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(12, "s3/rope_half_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);

        // Bind LSB-parity virtuals at [0, gammas] and [1, gammas]!
        std::vector<ExtField> pt_even, pt_odd;
        pt_even.reserve(zout.endpoint.size() + 1U);
        pt_odd.reserve(zout.endpoint.size() + 1U);
        pt_even.push_back(ExtField::zero());
        pt_even.insert(pt_even.end(), zout.endpoint.begin(), zout.endpoint.end());
        pt_odd.push_back(ExtField::one());
        pt_odd.insert(pt_odd.end(), zout.endpoint.begin(), zout.endpoint.end());

        {
            LinearForm l0;
            l0.add_hidden(zout.end_refs[6], ext_one);
            l0.add_table_eval(1U, T1_U_ROPE, pt_even, -ext_one);
            pcs.add_claim(std::move(l0));
            LinearForm l1;
            l1.add_hidden(zout.end_refs[7], ext_one);
            l1.add_table_eval(1U, T1_U_ROPE, pt_odd, -ext_one);
            pcs.add_claim(std::move(l1));
        }
        bind_u16(zout.end_refs[8], U16_ROPE_Y_LO, pt_even);
        bind_u8(zout.end_refs[9], U8_ROPE_Y_HI, pt_even);
        bind_u16(zout.end_refs[10], U16_ROPE_Y_LO, pt_odd);
        bind_u8(zout.end_refs[11], U8_ROPE_Y_HI, pt_odd);

        bind_u16(zout.end_refs[12], U16_ROPE_QROT_LO, zout.endpoint);
        bind_u8(zout.end_refs[13], U8_ROPE_QROT_HI, zout.endpoint);
        bind_u16(zout.end_refs[14], U16_ROPE_PHI, zout.endpoint);
        bind_u16(zout.end_refs[15], U16_ROPE_LOROT, zout.endpoint);
        bind_u16(zout.end_refs[16], U16_ROPE_CR_LO, zout.endpoint);
        bind_u16(zout.end_refs[17], U16_ROPE_SR_LO, zout.endpoint);
        bind_u12(zout.end_refs[18], U12_ROPE_R_CROT, zout.endpoint);
        bind_u12(zout.end_refs[19], U12_ROPE_R_SROT, zout.endpoint);
        bind_u16(zout.end_refs[20], U16_ROPE_YE_D0, zout.endpoint);
        bind_u16(zout.end_refs[21], U16_ROPE_YE_D1, zout.endpoint);
        bind_u12(zout.end_refs[22], U12_ROPE_R_YE, zout.endpoint);
        bind_u16(zout.end_refs[23], U16_ROPE_YO_D0, zout.endpoint);
        bind_u16(zout.end_refs[24], U16_ROPE_YO_D1, zout.endpoint);
        bind_u12(zout.end_refs[25], U12_ROPE_R_YO, zout.endpoint);
        bind_fn_idx(zout.end_refs[26], FN_ROPE_COS, zout.endpoint);
        bind_fn_val(zout.end_refs[27], FN_ROPE_COS, zout.endpoint);
        bind_fn_idx(zout.end_refs[28], FN_ROPE_SIN, zout.endpoint);
        bind_fn_val(zout.end_refs[29], FN_ROPE_SIN, zout.endpoint);
    }

    // ZC[13]: s3/swiglu_pw
    {
        const ExtField eta = tr.squeeze_ext("s3/swi_eta");
        const std::vector<uint32_t> shp = {tier.B_swiglu, T, D};
        const std::array<PcsColRef, 17> priv = {
            mk_ref("U_gate", 1, T1_U_GATE, shp),
            mk_ref("V_up", 1, T1_V_UP, shp),
            mk_ref("x_hi", 1, T1_SWI_X_HI, shp),
            mk_ref("s_neg", 1, T1_SWI_S_NEG, shp),
            mk_ref("s_pos", 1, T1_SWI_S_POS, shp),
            mk_ref("ys_s", 1, T1_SWI_Y_S, shp),
            mk_virt_ref("x_lo", shp), mk_virt_ref("sd0", shp), mk_virt_ref("sd1", shp),
            mk_virt_ref("fn_idx", shp), mk_virt_ref("v_tab", shp),
            mk_virt_ref("ys_ylo", shp), mk_virt_ref("ys_yhi", shp), mk_virt_ref("ys_r", shp),
            mk_virt_ref("ys_d0", shp), mk_virt_ref("ys_d1", shp), mk_virt_ref("ys_d2", shp),
        };
        std::array<std::vector<ExtField>, 11> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vb[0] = get_u16_ext(U16_SWI_X_LO);
            vb[1] = get_u16_ext(U16_SWI_SD0);
            vb[2] = get_u16_ext(U16_SWI_SD1);
            vb[3] = get_fn_idx_ext(FN_SWI_SILU);
            vb[4] = get_fn_val_ext(FN_SWI_SILU);
            vb[5] = get_u16_ext(U16_SWI_YLO);
            vb[6] = get_u8_ext(U8_SWI_YHI);
            vb[7] = get_u12_ext(U12_SWI_R);
            vb[8] = get_u16_ext(U16_SWI_D0);
            vb[9] = get_u16_ext(U16_SWI_D1);
            vb[10] = get_u8_ext(U8_SWI_D2);
            vd.reserve(11);
            for (size_t k = 0; k < 11; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12, ext_one, ext_16, fp_131071](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField x_idx = p[6] + ext_16 * p[2];
            const ExtField d_silu = p[7] + ext_16 * p[8];
            const ExtField s_silu = (ext_one - p[3] - p[4]) * p[10] + p[4] * p[0];
            const auto r_srs = eval_srs12(s_silu * p[1], p[11], p[12], p[13], p[5], p[14], p[15], p[16]);
            const std::array<ExtField, 12> rels = {
                p[2] * (ext_one - p[2]),
                p[3] * (ext_one - p[3]),
                p[4] * (ext_one - p[4]),
                p[3] * p[4],
                p[9] - x_idx,
                p[3] * x_idx,
                p[4] * (ExtField(fp_131071) - x_idx),
                p[0] - (x_idx - ext_16) + (p[3] - p[4]) * (ext_one + d_silu),
                r_srs[0], r_srs[1], r_srs[2], r_srs[3],
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(13, "s3/swiglu_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[6], U16_SWI_X_LO, zout.endpoint);
        bind_u16(zout.end_refs[7], U16_SWI_SD0, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_SWI_SD1, zout.endpoint);
        bind_fn_idx(zout.end_refs[9], FN_SWI_SILU, zout.endpoint);
        bind_fn_val(zout.end_refs[10], FN_SWI_SILU, zout.endpoint);
        bind_u16(zout.end_refs[11], U16_SWI_YLO, zout.endpoint);
        bind_u8(zout.end_refs[12], U8_SWI_YHI, zout.endpoint);
        bind_u12(zout.end_refs[13], U12_SWI_R, zout.endpoint);
        bind_u16(zout.end_refs[14], U16_SWI_D0, zout.endpoint);
        bind_u16(zout.end_refs[15], U16_SWI_D1, zout.endpoint);
        bind_u8(zout.end_refs[16], U8_SWI_D2, zout.endpoint);
    }

    // ------------------------------------------------------------------------
    // D. Step 4: Folded Lower-Triangular (T^2/2) + Diagonal (T/2) AttentionPool
    // ------------------------------------------------------------------------
    {
        const std::array<uint32_t, 3> shp_a3 = {tier.B_attn, T, D};
        const std::array<uint32_t, 1> fa_c = {2U};
        run_auth_fold("s4/fold_acc_attn",
                      mk_ref("Acc_attn", 1, T1_ACC_ATTN, {tier.B_attn, T, D}),
                      mk_ref("a_star_attn", 2, T2_A_STAR_ATTN, {tier.B_attn, T}, {}, true),
                      shp_a3, fa_c, ch.alpha_av_c);
        run_auth_fold("s4/fold_v_attn",
                      mk_ref("V_attn", 1, T1_V_ATTN, {tier.B_attn, T, D}),
                      mk_ref("v_star_attn", 2, T2_V_STAR_ATTN, {tier.B_attn, T}, {}, true),
                      shp_a3, fa_c, ch.alpha_av_c);
    }

    // ZC[14]: s4/attn_feat3_pw
    {
        const ExtField eta = tr.squeeze_ext("s4/feat3_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, T, D};
        const std::array<PcsColRef, 18> priv = {
            mk_ref("Q_attn", 1, T1_Q_ATTN, shp),
            mk_ref("q_scale", 0, ST_Q_SCALE, shp, {0U}),
            mk_ref("qh_s", 1, T1_ATTN_QH_S, shp),
            mk_ref("Acc_attn", 1, T1_ACC_ATTN, shp),
            mk_ref("Z_attn", 1, T1_ATTN_Z, shp, {0U, 1U}),
            mk_virt_ref("qh_ylo", shp), mk_virt_ref("qh_yhi", shp), mk_virt_ref("qh_r", shp),
            mk_virt_ref("qh_d0", shp), mk_virt_ref("qh_d1", shp),
            mk_virt_ref("oa_ylo", shp), mk_virt_ref("oa_yhi", shp),
            mk_virt_ref("ra_l0", shp), mk_virt_ref("ra_l1", shp), mk_virt_ref("ra_l2", shp),
            mk_virt_ref("rg_l0", shp), mk_virt_ref("rg_l1", shp), mk_virt_ref("rg_l2", shp),
        };
        std::array<std::vector<ExtField>, 13> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vb[0] = get_u16_ext(U16_ATTN_QH_YLO);
            vb[1] = get_u8_ext(U8_ATTN_QH_YHI);
            vb[2] = get_u12_ext(U12_ATTN_QH_R);
            vb[3] = get_u16_ext(U16_ATTN_QH_D0);
            vb[4] = get_u16_ext(U16_ATTN_QH_D1);
            vb[5] = get_u16_ext(U16_ATTN_OA_YLO);
            vb[6] = get_u8_ext(U8_ATTN_OA_YHI);
            vb[7] = get_u16_ext(U16_ATTN_RA_L0);
            vb[8] = get_u16_ext(U16_ATTN_RA_L1);
            vb[9] = get_u8_ext(U8_ATTN_RA_L2);
            vb[10] = get_u16_ext(U16_ATTN_RG_L0);
            vb[11] = get_u16_ext(U16_ATTN_RG_L1);
            vb[12] = get_u8_ext(U8_ATTN_RG_L2);
            vd.reserve(13);
            for (size_t k = 0; k < 13; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12, ext_one, ext_two, ext_16, fp_24p1, fp_32](
                            const ExtField* p, const ExtField*) -> ExtField {
            const auto r_qh = eval_srs12(p[0] * p[1], p[5], p[6], p[7], p[2], p[8], p[9], ExtField::zero());
            const ExtField o_tilde = p[10] + ext_16 * p[11];
            const ExtField rem = p[12] + ext_16 * p[13] + ExtField(fp_32) * p[14];
            const ExtField rg = p[15] + ext_16 * p[16] + ExtField(fp_32) * p[17];
            const std::array<ExtField, 6> rels = {
                r_qh[0], r_qh[1], r_qh[2], r_qh[3],
                ext_two * p[3] + ExtField(fp_24p1) * p[4] - ext_two * p[4] * o_tilde - rem,
                ext_two * p[4] - ext_one - rem - rg,
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(14, "s4/attn_feat3_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        bind_u16(zout.end_refs[5], U16_ATTN_QH_YLO, zout.endpoint);
        bind_u8(zout.end_refs[6], U8_ATTN_QH_YHI, zout.endpoint);
        bind_u12(zout.end_refs[7], U12_ATTN_QH_R, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_ATTN_QH_D0, zout.endpoint);
        bind_u16(zout.end_refs[9], U16_ATTN_QH_D1, zout.endpoint);
        bind_u16(zout.end_refs[10], U16_ATTN_OA_YLO, zout.endpoint);
        bind_u8(zout.end_refs[11], U8_ATTN_OA_YHI, zout.endpoint);
        bind_u16(zout.end_refs[12], U16_ATTN_RA_L0, zout.endpoint);
        bind_u16(zout.end_refs[13], U16_ATTN_RA_L1, zout.endpoint);
        bind_u8(zout.end_refs[14], U8_ATTN_RA_L2, zout.endpoint);
        bind_u16(zout.end_refs[15], U16_ATTN_RG_L0, zout.endpoint);
        bind_u16(zout.end_refs[16], U16_ATTN_RG_L1, zout.endpoint);
        bind_u8(zout.end_refs[17], U8_ATTN_RG_L2, zout.endpoint);
    }

    // ZC[15]: s4/attn_tri_pw over Triangle (B_attn, T/2, T)
    {
        const ExtField eta = tr.squeeze_ext("s4/tri_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, Th, T};
        const std::array<PcsColRef, 22> priv = {
            mk_ref("M_win", 1, T1_ATTN_MWIN, shp),
            mk_ref("S_qk", 1, T1_ATTN_SQK, shp),
            mk_ref("u_diff", 1, T1_ATTN_UDIFF, shp),
            mk_ref("b_big", 1, T1_ATTN_BBIG, shp),
            mk_ref("E_tri", 1, T1_ATTN_E_TRI, shp),
            mk_ref("W_swa", 0, ST_W_SWA, shp, {0U}),
            mk_virt_ref("I_le", shp, {1U, 2U}),
            mk_virt_ref("mmax_lo", shp, {0U, 1U}),
            mk_virt_ref("mmax_hirev", shp, {0U, 1U}),
            mk_virt_ref("din_l0", shp), mk_virt_ref("din_l1", shp),
            mk_virt_ref("dout_l0", shp), mk_virt_ref("dout_l1", shp),
            mk_virt_ref("sqk_l0", shp), mk_virt_ref("sqk_l1", shp), mk_virt_ref("sqk_l2", shp),
            mk_virt_ref("u_idx", shp),
            mk_virt_ref("dbig_l0", shp), mk_virt_ref("dbig_l1", shp), mk_virt_ref("dbig_l2", shp),
            mk_virt_ref("exp_idx", shp), mk_virt_ref("raw_exp", shp),
        };
        const std::array<PublicCol, 2> pub = {
            PublicCol::physical_index(shp, {1U}, "a_idx"),
            PublicCol::physical_index(shp, {2U}, "b_idx"),
        };
        std::vector<ExtField> mmax_lo_v, mmax_hr_v;
        std::array<std::vector<ExtField>, 13> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            mmax_lo_v.resize(static_cast<size_t>(tier.B_attn) * Th);
            mmax_hr_v.resize(static_cast<size_t>(tier.B_attn) * Th);
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t a = 0; a < Th; ++a) {
                    mmax_lo_v[static_cast<size_t>(h) * Th + a] =
                        ExtField(Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + a]));
                    mmax_hr_v[static_cast<size_t>(h) * Th + a] =
                        ExtField(Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + (T - 1U - a)]));
                }
            }
            vb[0] = get_u16_ext(U16_ATTN_DIN_L0);
            vb[1] = get_u8_ext(U8_ATTN_DIN_L1);
            vb[2] = get_u16_ext(U16_ATTN_DOUT_L0);
            vb[3] = get_u8_ext(U8_ATTN_DOUT_L1);
            vb[4] = get_u16_ext(U16_ATTN_SQK_L0);
            vb[5] = get_u16_ext(U16_ATTN_SQK_L1);
            vb[6] = get_u16_ext(U16_ATTN_SQK_L2);
            vb[7] = get_u16_ext(U16_ATTN_UIDX);
            vb[8] = get_u16_ext(U16_ATTN_DBIG_L0);
            vb[9] = get_u16_ext(U16_ATTN_DBIG_L1);
            vb[10] = get_u16_ext(U16_ATTN_DBIG_L2);
            vb[11] = get_fn_idx_ext(FN_ATTN_EXP_TRI);
            vb[12] = get_fn_val_ext(FN_ATTN_EXP_TRI);
            vd.reserve(16);
            vd.push_back(VirtualExtColData{i_le_ext});
            vd.push_back(VirtualExtColData{mmax_lo_v});
            vd.push_back(VirtualExtColData{mmax_hr_v});
            for (size_t k = 0; k < 13; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_two, ext_16, fp_32, fp_47, fp_exp_off](
                            const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField mwin = p[0];
            const ExtField sqk = p[1];
            const ExtField udiff = p[2];
            const ExtField bbig = p[3];
            const ExtField ile = p[6];
            const ExtField diff_tj = (ext_two * ile - ext_one) * (b[0] - b[1]);
            const ExtField din = p[9] + ext_16 * p[10];
            const ExtField dout = p[11] + ext_16 * p[12];
            const ExtField sqk_u = p[13] + ext_16 * p[14] + ExtField(fp_32) * p[15];
            const ExtField dbig = p[17] + ext_16 * p[18] + ExtField(fp_32) * p[19];
            const ExtField mmax_tri = ile * p[7] + (ext_one - ile) * p[8];
            const std::array<ExtField, 11> rels = {
                mwin * (ext_one - mwin),
                bbig * (ext_one - bbig),
                din - mwin * (p[5] - ext_one - diff_tj),
                dout - (ext_one - mwin) * (diff_tj - p[5]),
                (sqk + ExtField(fp_47)) - sqk_u,
                udiff - mwin * (mmax_tri - sqk),
                (ext_one - bbig) * (udiff - p[16]),
                bbig * p[16],
                dbig - bbig * (udiff - ext_16),
                p[20] - (ExtField(fp_exp_off) + p[16]),
                p[4] - mwin * (ext_one - bbig) * p[21],
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(15, "s4/attn_tri_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);  // [r_h, r_a, r_b]
        {
            LinearForm l_ile;
            l_ile.add_hidden(zout.end_refs[6], ext_one);
            l_ile.add_const(-eval_i_le_mle(ax[1], ax[2]));
            pcs.add_claim(std::move(l_ile));

            std::vector<ExtField> rt_lo = ax[1];
            rt_lo.push_back(ExtField::zero());
            const std::array<std::vector<ExtField>, 2> p_lo = {ax[0], rt_lo};
            LinearForm l_mlo;
            l_mlo.add_hidden(zout.end_refs[7], ext_one);
            l_mlo.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_lo), -ext_one);
            pcs.add_claim(std::move(l_mlo));

            std::vector<ExtField> rt_hr = complement_point(ax[1]);
            rt_hr.push_back(ExtField::one());
            const std::array<std::vector<ExtField>, 2> p_hr = {ax[0], rt_hr};
            LinearForm l_mhr;
            l_mhr.add_hidden(zout.end_refs[8], ext_one);
            l_mhr.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_hr), -ext_one);
            pcs.add_claim(std::move(l_mhr));
        }
        bind_u16(zout.end_refs[9], U16_ATTN_DIN_L0, zout.endpoint);
        bind_u8(zout.end_refs[10], U8_ATTN_DIN_L1, zout.endpoint);
        bind_u16(zout.end_refs[11], U16_ATTN_DOUT_L0, zout.endpoint);
        bind_u8(zout.end_refs[12], U8_ATTN_DOUT_L1, zout.endpoint);
        bind_u16(zout.end_refs[13], U16_ATTN_SQK_L0, zout.endpoint);
        bind_u16(zout.end_refs[14], U16_ATTN_SQK_L1, zout.endpoint);
        bind_u16(zout.end_refs[15], U16_ATTN_SQK_L2, zout.endpoint);
        bind_u16(zout.end_refs[16], U16_ATTN_UIDX, zout.endpoint);
        bind_u16(zout.end_refs[17], U16_ATTN_DBIG_L0, zout.endpoint);
        bind_u16(zout.end_refs[18], U16_ATTN_DBIG_L1, zout.endpoint);
        bind_u16(zout.end_refs[19], U16_ATTN_DBIG_L2, zout.endpoint);
        bind_fn_idx(zout.end_refs[20], FN_ATTN_EXP_TRI, zout.endpoint);
        bind_fn_val(zout.end_refs[21], FN_ATTN_EXP_TRI, zout.endpoint);
    }

    // ZC[16]: s4/attn_diag_pw over Diagonal (B_attn, T/2)
    {
        const ExtField eta = tr.squeeze_ext("s4/diag_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, Th};
        const std::array<PcsColRef, 13> priv = {
            mk_ref("Sqk_d", 1, T1_ATTN_SQK_DIAG, shp),
            mk_ref("bbig_d", 1, T1_ATTN_BBIG_DIAG, shp),
            mk_ref("Ediag", 1, T1_ATTN_E_DIAG, shp),
            mk_virt_ref("mmax_hi", shp),
            mk_virt_ref("sqkd_l0", shp), mk_virt_ref("sqkd_l1", shp), mk_virt_ref("sqkd_l2", shp),
            mk_virt_ref("uidx_d", shp),
            mk_virt_ref("dbigd_l0", shp), mk_virt_ref("dbigd_l1", shp), mk_virt_ref("dbigd_l2", shp),
            mk_virt_ref("expd_idx", shp), mk_virt_ref("raw_exp_d", shp),
        };
        std::vector<ExtField> mmax_hi_v;
        std::array<std::vector<ExtField>, 9> vb;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            mmax_hi_v.resize(static_cast<size_t>(tier.B_attn) * Th);
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t a = 0; a < Th; ++a) {
                    mmax_hi_v[static_cast<size_t>(h) * Th + a] =
                        ExtField(Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + (Th + a)]));
                }
            }
            vb[0] = get_u16_ext(U16_ATTN_SQKD_L0);
            vb[1] = get_u16_ext(U16_ATTN_SQKD_L1);
            vb[2] = get_u16_ext(U16_ATTN_SQKD_L2);
            vb[3] = get_u16_ext(U16_ATTN_UIDX_D);
            vb[4] = get_u16_ext(U16_ATTN_DBIGD_L0);
            vb[5] = get_u16_ext(U16_ATTN_DBIGD_L1);
            vb[6] = get_u16_ext(U16_ATTN_DBIGD_L2);
            vb[7] = get_fn_idx_ext(FN_ATTN_EXP_DIAG);
            vb[8] = get_fn_val_ext(FN_ATTN_EXP_DIAG);
            vd.reserve(10);
            vd.push_back(VirtualExtColData{mmax_hi_v});
            for (size_t k = 0; k < 9; ++k) vd.push_back(VirtualExtColData{vb[k]});
        }
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [eta, ext_one, ext_16, fp_32, fp_47, fp_exp_off](
                            const ExtField* p, const ExtField*) -> ExtField {
            const ExtField sqkd_u = p[4] + ext_16 * p[5] + ExtField(fp_32) * p[6];
            const ExtField u_d = p[3] - p[0];
            const ExtField db_d = p[8] + ext_16 * p[9] + ExtField(fp_32) * p[10];
            const std::array<ExtField, 7> rels = {
                p[1] * (ext_one - p[1]),
                (p[0] + ExtField(fp_47)) - sqkd_u,
                (ext_one - p[1]) * (u_d - p[7]),
                p[1] * p[7],
                db_d - p[1] * (u_d - ext_16),
                p[11] - (ExtField(fp_exp_off) + p[7]),
                p[2] - (ext_one - p[1]) * p[12],
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(16, "s4/attn_diag_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);  // [r_h, r_a]
        {
            std::vector<ExtField> rt_hi = ax[1];
            rt_hi.push_back(ExtField::one());
            const std::array<std::vector<ExtField>, 2> p_hi = {ax[0], rt_hi};
            LinearForm lf;
            lf.add_hidden(zout.end_refs[3], ext_one);
            lf.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_hi), -ext_one);
            pcs.add_claim(std::move(lf));
        }
        bind_u16(zout.end_refs[4], U16_ATTN_SQKD_L0, zout.endpoint);
        bind_u16(zout.end_refs[5], U16_ATTN_SQKD_L1, zout.endpoint);
        bind_u16(zout.end_refs[6], U16_ATTN_SQKD_L2, zout.endpoint);
        bind_u16(zout.end_refs[7], U16_ATTN_UIDX_D, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_ATTN_DBIGD_L0, zout.endpoint);
        bind_u16(zout.end_refs[9], U16_ATTN_DBIGD_L1, zout.endpoint);
        bind_u16(zout.end_refs[10], U16_ATTN_DBIGD_L2, zout.endpoint);
        bind_fn_idx(zout.end_refs[11], FN_ATTN_EXP_DIAG, zout.endpoint);
        bind_fn_val(zout.end_refs[12], FN_ATTN_EXP_DIAG, zout.endpoint);
    }

    // ZC[17]: s4/attn_row_pw over Per-Row (B_attn, T)
    {
        const ExtField eta = tr.squeeze_ext("s4/row_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, T};
        const std::array<PcsColRef, 9> priv = {
            mk_ref("m_max", 1, T1_ATTN_MMAX, shp),
            mk_ref("j_peak", 1, T1_ATTN_JPEAK, shp),
            mk_ref("b_pk_tri", 1, T1_ATTN_BPK_TRI, shp),
            mk_ref("a_pk", 1, T1_ATTN_APK, shp),
            mk_ref("b_pk", 1, T1_ATTN_BPK, shp),
            mk_virt_ref("b_t_hi", shp, {1U}),
            mk_virt_ref("sqk_diag_ext", shp),
            mk_virt_ref("dpk_l0", shp),
            mk_virt_ref("dpk_l1", shp),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::physical_index(shp, {1U}, "t_idx")};
        std::vector<ExtField> bthi_v, sqkd_ext_v, dpk0_v, dpk1_v;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            bthi_v.resize(T);
            for (uint32_t t = 0; t < T; ++t) bthi_v[t] = (t >= Th) ? ExtField::one() : ExtField::zero();
            sqkd_ext_v.resize(static_cast<size_t>(tier.B_attn) * T);
            const auto sqkd_fp = tree1_opt->extract_table_fp(T1_ATTN_SQK_DIAG);
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t t = 0; t < T; ++t) {
                    sqkd_ext_v[static_cast<size_t>(h) * T + t] = ExtField(sqkd_fp[static_cast<size_t>(h) * Th + (t & (Th - 1U))]);
                }
            }
            dpk0_v = get_u16_ext(U16_ATTN_DPK_L0);
            dpk1_v = get_u8_ext(U8_ATTN_DPK_L1);
            vd = {VirtualExtColData{bthi_v}, VirtualExtColData{sqkd_ext_v},
                  VirtualExtColData{dpk0_v}, VirtualExtColData{dpk1_v}};
        }
        const ExtField ext_tm1(Fp::from_raw_unchecked(T - 1U));
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_16, ext_tm1](const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField btri = p[2];
            const ExtField bthi = p[5];
            const ExtField om_btri = ext_one - btri;
            const ExtField om_bthi = ext_one - bthi;
            const ExtField dpk = p[7] + ext_16 * p[8];
            const std::array<ExtField, 7> rels = {
                btri * om_btri,
                om_bthi * om_btri,
                om_btri * (p[1] - b[0]),
                om_btri * (p[0] - p[6]),
                btri * (p[3] - (om_bthi * b[0] + bthi * (ext_tm1 - b[0]))),
                btri * (p[4] - (om_bthi * p[1] + bthi * (ext_tm1 - p[1]))),
                dpk - btri * (b[0] - p[1] - bthi),
            };
            return horner_batch_ext(rels, eta);
        };
        const auto zout = run_zc(17, "s4/attn_row_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);  // [r_h, r_t]
        {
            LinearForm l_bthi;
            l_bthi.add_hidden(zout.end_refs[5], ext_one);
            l_bthi.add_const(-ax[1].back());
            pcs.add_claim(std::move(l_bthi));

            std::vector<ExtField> rt_lo(ax[1].begin(), ax[1].end() - 1);
            const std::array<std::vector<ExtField>, 2> p_d = {ax[0], rt_lo};
            LinearForm l_sd;
            l_sd.add_hidden(zout.end_refs[6], ext_one);
            l_sd.add_table_eval(1U, T1_ATTN_SQK_DIAG, join_axis_points(p_d), -ext_one);
            pcs.add_claim(std::move(l_sd));
        }
        bind_u16(zout.end_refs[7], U16_ATTN_DPK_L0, zout.endpoint);
        bind_u8(zout.end_refs[8], U8_ATTN_DPK_L1, zout.endpoint);
    }

    // ZC[18]: s4/attn_qk_tri over (B_attn, T/2, T, D)
    {
        const auto tau_qk = tr.squeeze_ext_vec("s4/tau_qk_tri", log2_exact_u64(static_cast<uint64_t>(tier.B_attn) * Th * T));
        const std::vector<uint32_t> shp = {tier.B_attn, Th, T, D};
        const std::array<PcsColRef, 5> priv = {
            mk_virt_ref("I_le", shp, {1U, 2U}),
            mk_virt_ref("qhat_lo", shp, {0U, 1U, 3U}),
            mk_virt_ref("qhat_hi", shp, {0U, 1U, 3U}),
            mk_ref("K_attn", 1, T1_K_ATTN, shp, {0U, 2U, 3U}),
            mk_virt_ref("K_rev", shp, {0U, 2U, 3U}),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::eq_point(shp, tau_qk, {0U, 1U, 2U}, "eq_tau_qk")};
        LinearForm start_f;
        start_f.add_table_eval(1U, T1_ATTN_SQK, tau_qk, ExtField(fp_4096));
        const auto& pl_rqk = plan.u12_plan.slice(U12_ATTN_R_QK);
        start_f.add_table_eval(1U, plan.t1_u12_base + pl_rqk.chunk_idx, pl_rqk.extend_point(tau_qk), ext_one);
        start_f.add_const(-ExtField(fp_2048));

        std::vector<ExtField> qh_lo_v, qh_hi_v, k_rev_v;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t qsz = static_cast<size_t>(tier.B_attn) * Th * D;
            qh_lo_v.resize(qsz);
            qh_hi_v.resize(qsz);
            k_rev_v.resize(static_cast<size_t>(tier.B_attn) * T * D);
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t a = 0; a < Th; ++a) {
                    const size_t dst = (static_cast<size_t>(h) * Th + a) * D;
                    const size_t s_lo = (static_cast<size_t>(h) * T + a) * D;
                    const size_t s_hi = (static_cast<size_t>(h) * T + (T - 1U - a)) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        qh_lo_v[dst + c] = ExtField(Fp::from_signed(bus_opt->Q_hat[s_lo + c]));
                        qh_hi_v[dst + c] = ExtField(Fp::from_signed(bus_opt->Q_hat[s_hi + c]));
                    }
                }
                for (uint32_t b = 0; b < T; ++b) {
                    const size_t dst = (static_cast<size_t>(h) * T + b) * D;
                    const size_t s_rev = (static_cast<size_t>(h) * T + (T - 1U - b)) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        k_rev_v[dst + c] = ExtField(Fp::from_signed(bus_opt->K_attn[s_rev + c]));
                    }
                }
            }
            vd = {VirtualExtColData{i_le_ext}, VirtualExtColData{qh_lo_v},
                  VirtualExtColData{qh_hi_v}, VirtualExtColData{k_rev_v}};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [ext_one](const ExtField* p, const ExtField* b) -> ExtField {
            return b[0] * (p[0] * p[1] * p[3] + (ext_one - p[0]) * p[2] * p[4]);
        };
        const auto zout = run_zc(18, "s4/attn_qk_tri", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);  // [r_h, r_a, r_b, r_c]
        {
            LinearForm l_ile;
            l_ile.add_hidden(zout.end_refs[0], ext_one);
            l_ile.add_const(-eval_i_le_mle(ax[1], ax[2]));
            pcs.add_claim(std::move(l_ile));

            auto bind_qhat = [&](const HiddenScalarRef& hr, std::vector<ExtField> rt_pt) {
                const std::array<std::vector<ExtField>, 3> qp = {ax[0], std::move(rt_pt), ax[3]};
                const auto pt3 = join_axis_points(qp);
                const auto& pl_lo = plan.u16_plan.slice(U16_ATTN_QH_YLO);
                const auto& pl_hi = plan.u8_plan.slice(U8_ATTN_QH_YHI);
                LinearForm lf;
                lf.add_hidden(hr, ext_one);
                lf.add_table_eval(1U, plan.t1_u16_base + pl_lo.chunk_idx, pl_lo.extend_point(pt3), -ext_one);
                lf.add_table_eval(1U, plan.t1_u8_base + pl_hi.chunk_idx, pl_hi.extend_point(pt3), -ext_16);
                lf.add_const(ext_23);
                pcs.add_claim(std::move(lf));
            };
            std::vector<ExtField> rt_lo = ax[1];
            rt_lo.push_back(ExtField::zero());
            bind_qhat(zout.end_refs[1], std::move(rt_lo));

            std::vector<ExtField> rt_hr = complement_point(ax[1]);
            rt_hr.push_back(ExtField::one());
            bind_qhat(zout.end_refs[2], std::move(rt_hr));

            const std::array<std::vector<ExtField>, 3> kp = {ax[0], complement_point(ax[2]), ax[3]};
            LinearForm l_kr;
            l_kr.add_hidden(zout.end_refs[4], ext_one);
            l_kr.add_table_eval(1U, T1_K_ATTN, join_axis_points(kp), -ext_one);
            pcs.add_claim(std::move(l_kr));
        }
    }

    // ZC[19]: s4/attn_qk_diag over (B_attn, T/2, D)
    {
        const auto tau_qkd = tr.squeeze_ext_vec("s4/tau_qk_diag", log2_exact_u64(static_cast<uint64_t>(tier.B_attn) * Th));
        const std::vector<uint32_t> shp = {tier.B_attn, Th, D};
        const std::array<PcsColRef, 2> priv = {
            mk_virt_ref("qhat_diag", shp),
            mk_virt_ref("k_diag", shp),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::eq_point(shp, tau_qkd, {0U, 1U}, "eq_tau_qkd")};
        LinearForm start_f;
        start_f.add_table_eval(1U, T1_ATTN_SQK_DIAG, tau_qkd, ExtField(fp_4096));
        const auto& pl_rqkd = plan.u12_plan.slice(U12_ATTN_R_QK_DIAG);
        start_f.add_table_eval(1U, plan.t1_u12_base + pl_rqkd.chunk_idx, pl_rqkd.extend_point(tau_qkd), ext_one);
        start_f.add_const(-ExtField(fp_2048));

        std::vector<ExtField> qhd_v, kd_v;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t sz = static_cast<size_t>(tier.B_attn) * Th * D;
            qhd_v.resize(sz);
            kd_v.resize(sz);
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t a = 0; a < Th; ++a) {
                    const size_t dst = (static_cast<size_t>(h) * Th + a) * D;
                    const size_t src = (static_cast<size_t>(h) * T + (Th + a)) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        qhd_v[dst + c] = ExtField(Fp::from_signed(bus_opt->Q_hat[src + c]));
                        kd_v[dst + c] = ExtField(Fp::from_signed(bus_opt->K_attn[src + c]));
                    }
                }
            }
            vd = {VirtualExtColData{qhd_v}, VirtualExtColData{kd_v}};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return b[0] * p[0] * p[1]; };
        const auto zout = run_zc(19, "s4/attn_qk_diag", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);  // [r_h, r_a, r_c]
        std::vector<ExtField> rt_hi = ax[1];
        rt_hi.push_back(ExtField::one());
        const std::array<std::vector<ExtField>, 3> pt3_ax = {ax[0], std::move(rt_hi), ax[2]};
        const auto pt3 = join_axis_points(pt3_ax);
        {
            const auto& pl_lo = plan.u16_plan.slice(U16_ATTN_QH_YLO);
            const auto& pl_hi = plan.u8_plan.slice(U8_ATTN_QH_YHI);
            LinearForm lq;
            lq.add_hidden(zout.end_refs[0], ext_one);
            lq.add_table_eval(1U, plan.t1_u16_base + pl_lo.chunk_idx, pl_lo.extend_point(pt3), -ext_one);
            lq.add_table_eval(1U, plan.t1_u8_base + pl_hi.chunk_idx, pl_hi.extend_point(pt3), -ext_16);
            lq.add_const(ext_23);
            pcs.add_claim(std::move(lq));

            LinearForm lk;
            lk.add_hidden(zout.end_refs[1], ext_one);
            lk.add_table_eval(1U, T1_K_ATTN, pt3, -ext_one);
            pcs.add_claim(std::move(lk));
        }
    }

    // ZC[20]: s4/attn_z_sum over Triangle (B_attn, T/2, T)
    {
        const auto tau_z = tr.squeeze_ext_vec("s4/tau_z", log2_exact_u64(static_cast<uint64_t>(tier.B_attn) * T));
        const auto tz_ax = split_axis_points(tau_z, std::array<uint32_t, 2>{tier.B_attn, T});
        const std::vector<ExtField>& tau_h = tz_ax[0];
        const std::vector<ExtField> tau_t_lo(tz_ax[1].begin(), tz_ax[1].end() - 1);
        const ExtField tau_t_hi = tz_ax[1].back();
        const std::vector<ExtField> tau_t_lorev = complement_point(tau_t_lo);

        const std::vector<uint32_t> shp = {tier.B_attn, Th, T};
        const std::array<PcsColRef, 2> priv = {
            mk_virt_ref("I_le", shp, {1U, 2U}),
            mk_ref("E_tri", 1, T1_ATTN_E_TRI, shp),
        };
        const std::array<PublicCol, 3> pub = {
            PublicCol::eq_point(shp, tau_h, {0U}, "eq_th"),
            PublicCol::eq_point(shp, tau_t_lo, {1U}, "eq_tlo"),
            PublicCol::eq_point(shp, tau_t_lorev, {1U}, "eq_tlorev"),
        };
        const std::array<std::vector<ExtField>, 2> diag_pt_ax = {tau_h, tau_t_lo};
        LinearForm start_f;
        start_f.add_table_eval(1U, T1_ATTN_Z, tau_z, ext_one);
        start_f.add_table_eval(1U, T1_ATTN_E_DIAG, join_axis_points(diag_pt_ax), -tau_t_hi);

        const std::array<VirtualExtColData, 1> vd = {VirtualExtColData{i_le_ext}};
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [ext_one, tau_t_hi](const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField om_hi = ext_one - tau_t_hi;
            const ExtField w_t = om_hi * b[1] * p[0] + tau_t_hi * b[2] * (ext_one - p[0]);
            return b[0] * w_t * p[1];
        };
        const auto zout = run_zc(20, "s4/attn_z_sum", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f, {}, vd);
        const auto ax = split_axis_points(zout.endpoint, shp);
        LinearForm l_ile;
        l_ile.add_hidden(zout.end_refs[0], ext_one);
        l_ile.add_const(-eval_i_le_mle(ax[1], ax[2]));
        pcs.add_claim(std::move(l_ile));
    }

    // ZC[21] & ZC[22]: s4/attn_av_diag & s4/attn_av_tri
    {
        const auto tau_av = tr.squeeze_ext_vec("s4/tau_av", log2_exact_u64(static_cast<uint64_t>(tier.B_attn) * T));
        const auto tav_ax = split_axis_points(tau_av, std::array<uint32_t, 2>{tier.B_attn, T});
        const std::vector<ExtField>& tau_h = tav_ax[0];
        const std::vector<ExtField> tau_t_lo(tav_ax[1].begin(), tav_ax[1].end() - 1);
        const ExtField tau_t_hi = tav_ax[1].back();
        const std::vector<ExtField> tau_t_lorev = complement_point(tau_t_lo);
        const std::array<std::vector<ExtField>, 2> diag_pt_ax = {tau_h, tau_t_lo};
        const auto tau_diag = join_axis_points(diag_pt_ax);

        std::vector<ExtField> vstar_hi_v, vstar_rev_v;
        HiddenScalarRef diag_ref;
        if constexpr (IsProver) {
            const auto vs_ext = tree2_opt->extract_table_ext(T2_V_STAR_ATTN);
            const auto ed_fp = tree1_opt->extract_table_fp(T1_ATTN_E_DIAG);
            const auto eq_d = build_eq_table_local(tau_diag);
            vstar_hi_v.resize(static_cast<size_t>(tier.B_attn) * Th);
            vstar_rev_v.resize(static_cast<size_t>(tier.B_attn) * T);
            ExtField s_diag = ExtField::zero();
            for (uint32_t h = 0; h < tier.B_attn; ++h) {
                for (uint32_t a = 0; a < Th; ++a) {
                    const size_t idx = static_cast<size_t>(h) * Th + a;
                    vstar_hi_v[idx] = vs_ext[static_cast<size_t>(h) * T + (Th + a)];
                    s_diag += eq_d[idx] * ExtField(ed_fp[idx]) * vstar_hi_v[idx];
                }
                for (uint32_t b = 0; b < T; ++b) {
                    vstar_rev_v[static_cast<size_t>(h) * T + b] = vs_ext[static_cast<size_t>(h) * T + (T - 1U - b)];
                }
            }
            diag_ref = pcs.mask_scalar(s_diag);
            proof_inout.s_attn_diag_shown = diag_ref.shown;
        } else {
            const uint32_t sl = pcs.alloc_mask_slots(1);
            diag_ref = HiddenScalarRef{sl, proof_inout.s_attn_diag_shown, ExtField::one()};
        }
        tr.absorb_ext("s4/attn_diag_shown", diag_ref.shown);

        // ZC[21]: EQ_EVAL on (B_attn, T/2)
        {
            const std::vector<uint32_t> shp = {tier.B_attn, Th};
            const std::array<PcsColRef, 2> priv = {
                mk_ref("Ediag", 1, T1_ATTN_E_DIAG, shp),
                mk_virt_ref("vstar_hi", shp),
            };
            LinearForm start_d;
            start_d.add_hidden(diag_ref, ext_one);
            const std::array<VirtualExtColData, 1> vd = {VirtualExtColData{vstar_hi_v}};
            PointwisePolyCallback poly;
            poly.degree = 2U;
            poly.priv_degree = 2U;
            poly.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField { return p[0] * p[1]; };
            const auto zout = run_zc(21, "s4/attn_av_diag", ZeroCheckMode::EQ_EVAL, shp, priv, {}, poly, &start_d, tau_diag, vd);
            const auto ax = split_axis_points(zout.endpoint, shp);
            std::vector<ExtField> rt_hi = ax[1];
            rt_hi.push_back(ExtField::one());
            const std::array<std::vector<ExtField>, 2> vp = {ax[0], std::move(rt_hi)};
            LinearForm lf;
            lf.add_hidden(zout.end_refs[1], ext_one);
            lf.add_table_eval(2U, T2_V_STAR_ATTN, join_axis_points(vp), -ext_one);
            pcs.add_claim(std::move(lf));
        }

        // ZC[22]: SUM on Triangle (B_attn, T/2, T)
        {
            const std::vector<uint32_t> shp = {tier.B_attn, Th, T};
            const std::array<PcsColRef, 4> priv = {
                mk_virt_ref("I_le", shp, {1U, 2U}),
                mk_ref("E_tri", 1, T1_ATTN_E_TRI, shp),
                mk_ref("v_star", 2, T2_V_STAR_ATTN, shp, {0U, 2U}, true),
                mk_virt_ref("v_star_rev", shp, {0U, 2U}),
            };
            const std::array<PublicCol, 3> pub = {
                PublicCol::eq_point(shp, tau_h, {0U}, "eq_th"),
                PublicCol::eq_point(shp, tau_t_lo, {1U}, "eq_tlo"),
                PublicCol::eq_point(shp, tau_t_lorev, {1U}, "eq_tlorev"),
            };
            LinearForm start_tri;
            start_tri.add_table_eval(2U, T2_A_STAR_ATTN, tau_av, ext_one);
            start_tri.add_hidden(diag_ref, -tau_t_hi);

            const std::array<VirtualExtColData, 2> vd = {
                VirtualExtColData{i_le_ext}, VirtualExtColData{vstar_rev_v},
            };
            PointwisePolyCallback poly;
            poly.degree = 3U;
            poly.priv_degree = 3U;
            poly.eval_ext = [ext_one, tau_t_hi](const ExtField* p, const ExtField* b) -> ExtField {
                const ExtField om_hi = ext_one - tau_t_hi;
                const ExtField term0 = om_hi * b[1] * p[0] * p[2];
                const ExtField term1 = tau_t_hi * b[2] * (ext_one - p[0]) * p[3];
                return b[0] * (term0 + term1) * p[1];
            };
            const auto zout = run_zc(22, "s4/attn_av_tri", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_tri, {}, vd);
            const auto ax = split_axis_points(zout.endpoint, shp);
            {
                LinearForm l_ile;
                l_ile.add_hidden(zout.end_refs[0], ext_one);
                l_ile.add_const(-eval_i_le_mle(ax[1], ax[2]));
                pcs.add_claim(std::move(l_ile));

                const std::array<std::vector<ExtField>, 2> vrp = {ax[0], complement_point(ax[2])};
                LinearForm l_vr;
                l_vr.add_hidden(zout.end_refs[3], ext_one);
                l_vr.add_table_eval(2U, T2_V_STAR_ATTN, join_axis_points(vrp), -ext_one);
                pcs.add_claim(std::move(l_vr));
            }
        }
    }

    // ------------------------------------------------------------------------
    // E. Step 5: BusWiring 14-Port Folds, Inactive Drawer Zero & 13 LogUp-GKRs
    // ------------------------------------------------------------------------
    {
        const std::array<std::vector<ExtField>, 2> a_ztc = {ch.zeta_t, ch.zeta_c};
        const auto ztc_pt = join_axis_points(a_ztc);
        const std::array<uint32_t, 2> fa_12 = {1U, 2U};

        auto bus_fold = [&](std::string_view lbl, uint32_t src_t1, uint32_t dst_t2, uint32_t outer) {
            run_auth_fold(lbl,
                          mk_ref(std::string(lbl) + "_s", 1, src_t1, {outer, T, D}),
                          mk_ref(std::string(lbl) + "_d", 2, dst_t2, {outer}, {}, true),
                          std::array<uint32_t, 3>{outer, T, D}, fa_12, ztc_pt);
        };
        bus_fold("s5/fold_d_bus", T1_X, T2_D_BUS, tier.S_cap);
        bus_fold("s5/fold_rd_res", T1_RES_LIN, T2_RD_RES_LIN, tier.N_lin);
        bus_fold("s5/fold_rd_unorm", T1_U_NORM, T2_RD_U_NORM, tier.B_norm);
        bus_fold("s5/fold_rd_urope", T1_U_ROPE, T2_RD_U_ROPE, tier.B_rope);
        bus_fold("s5/fold_rd_ugate", T1_U_GATE, T2_RD_U_GATE, tier.B_swiglu);
        bus_fold("s5/fold_rd_vup", T1_V_UP, T2_RD_V_UP, tier.B_swiglu);
        bus_fold("s5/fold_rd_q", T1_Q_ATTN, T2_RD_Q_ATTN, tier.B_attn);
        bus_fold("s5/fold_rd_k", T1_K_ATTN, T2_RD_K_ATTN, tier.B_attn);
        bus_fold("s5/fold_rd_v", T1_V_ATTN, T2_RD_V_ATTN, tier.B_attn);
        bus_fold("s5/fold_wr_emb", T1_Y_EMB, T2_WR_Y_EMB, tier.B_emb_max);

        // 5 virtual int24 write-port folds (0 wire bytes!)
        verify_virtual_write_fold("s5/vwr_lin", T2_WR_Y_LIN, tier.N_lin, U16_LIN_Y_LO, U8_LIN_Y_HI);
        verify_virtual_write_fold("s5/vwr_norm", T2_WR_Y_NORM, tier.B_norm, U16_NORM_YN_YLO, U8_NORM_YN_YHI);
        verify_virtual_write_fold("s5/vwr_rope", T2_WR_Y_ROPE, tier.B_rope, U16_ROPE_Y_LO, U8_ROPE_Y_HI);
        verify_virtual_write_fold("s5/vwr_swi", T2_WR_Y_SWIGLU, tier.B_swiglu, U16_SWI_YLO, U8_SWI_YHI);
        verify_virtual_write_fold("s5/vwr_attn", T2_WR_O_ATTN, tier.B_attn, U16_ATTN_OA_YLO, U8_ATTN_OA_YHI);
    }

    // ZC[23]: s5/bus_inact
    {
        const ExtField eta = tr.squeeze_ext("s5/inact_eta");
        const std::vector<uint32_t> shp = {tier.S_cap};
        const std::array<PcsColRef, 3> priv = {
            mk_ref("active_drawer", 0, ST_ACTIVE_DRAWER, shp),
            mk_ref("d_bus", 2, T2_D_BUS, shp, {}, true),
            mk_ref("m_bus_reads", 1, T1_M_BUS_READS, shp),
        };
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [eta, ext_one](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField inact = ext_one - p[0];
            return inact * p[1] + eta * (inact * p[2]);
        };
        run_zc(23, "s5/bus_inact", ZeroCheckMode::POINTWISE, shp, priv, {}, poly);
    }

    // --- All 13 LogUp-GKR Proofs ---

    // LU[0]: s1/lu_emb
    {
        const std::vector<uint32_t> qshp = {tier.B_emb_max, T};
        const std::vector<uint32_t> tshp = {tier.R_cap, D};
        LogUpQuerySpec q;
        q.label = "emb_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("wid_emb", 1, T1_WID_EMB, qshp)),
            LookupAffineCol::from_pub(PublicCol::explicit_fp("r_tok", qshp, r_tok_fp, {1U})),
            LookupAffineCol::from_priv(mk_ref("y_star_emb", 2, T2_Y_STAR_EMB, qshp, {}, true)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);

        LogUpTableSpec tbl;
        tbl.label = "emb_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {0U}, "wid_idx")),
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {1U}, "r_idx")),
            LookupAffineCol::from_priv(mk_ref("w_star_emb", 2, T2_W_STAR_EMB, tshp, {}, true)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_emb", 1, T1_M_EMB, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(0, "s1/lu_emb", qs, tbl);
    }

    // LU[1]: s2/lu_lin_u
    {
        const std::vector<uint32_t> qshp = {tier.I_mm};
        const std::vector<uint32_t> tshp = {tier.S_cap};
        LogUpQuerySpec q;
        q.label = "lin_u_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("src_X", 0, ST_SRC_X, qshp)),
            LookupAffineCol::from_priv(mk_ref("u_tilde", 3, T3_U_TILDE, qshp, {}, true)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);
        LogUpTableSpec tbl;
        tbl.label = "lin_u_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {}, "s_idx")),
            LookupAffineCol::from_priv(mk_ref("x_tilde", 3, T3_X_TILDE, tshp, {}, true)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_lin_src_x", 1, T1_M_LIN_SRC_X, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(1, "s2/lu_lin_u", qs, tbl);
    }

    // LU[2]: s2/lu_lin_w
    {
        const std::vector<uint32_t> qshp = {tier.I_mm};
        const std::vector<uint32_t> tshp = {tier.R_cap};
        LogUpQuerySpec q;
        q.label = "lin_w_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("wid", 0, ST_WID, qshp)),
            LookupAffineCol::from_priv(mk_ref("w_tilde", 3, T3_W_TILDE, qshp, {}, true)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);
        LogUpTableSpec tbl;
        tbl.label = "lin_w_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {}, "r_idx")),
            LookupAffineCol::from_priv(mk_ref("wb_tilde", 3, T3_WB_TILDE, tshp, {}, true)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_lin_wid", 1, T1_M_LIN_WID, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(2, "s2/lu_lin_w", qs, tbl);
    }

    // LU[3]: s2/lu_lin_slot
    {
        const std::vector<uint32_t> qshp = {tier.I_mm};
        const std::vector<uint32_t> tshp = {tier.N_lin};
        LogUpQuerySpec q;
        q.label = "lin_slot_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("acc_slot", 0, ST_ACC_SLOT, qshp)),
            LookupAffineCol::from_priv(mk_ref("g_slot", 2, T2_G_SLOT, qshp, {}, true)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);
        LogUpTableSpec tbl;
        tbl.label = "lin_slot_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {}, "u_idx")),
            LookupAffineCol::from_pub(PublicCol::eq_point(tshp, ch.rho_u, {}, "eq_rho_u")),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_lin_slot", 1, T1_M_LIN_SLOT, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(3, "s2/lu_lin_slot", qs, tbl);
    }

    // LU[4]: s3/lu_norm_ggrp
    {
        const std::vector<uint32_t> qshp = {tier.B_norm};
        const std::vector<uint32_t> tshp = {tier.G_norm};
        LogUpQuerySpec q;
        q.label = "norm_ggrp_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("grp_id", 0, ST_GRP_ID, qshp)),
            LookupAffineCol::from_priv(mk_ref("g_grp", 2, T2_G_GRP, qshp, {}, true)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);
        LogUpTableSpec tbl;
        tbl.label = "norm_ggrp_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {}, "g_idx")),
            LookupAffineCol::from_pub(PublicCol::eq_point(tshp, ch.rho_g, {}, "eq_rho_g")),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_norm_grp", 1, T1_M_NORM_GRP, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(4, "s3/lu_norm_ggrp", qs, tbl);
    }

    // LU[5]: s3/lu_norm_rslot
    {
        const std::vector<uint32_t> qshp = {tier.B_norm, T};
        const std::vector<uint32_t> tshp = {tier.G_norm, T};
        LogUpQuerySpec q;
        q.label = "norm_rslot_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_priv(mk_ref("grp_id_2d", 0, ST_GRP_ID, qshp, {0U})),
            LookupAffineCol::from_pub(PublicCol::physical_index(qshp, {1U}, "t_idx")),
            LookupAffineCol::from_priv(mk_ref("r_slot", 1, T1_R_SLOT, qshp)),
        };
        q.mu_is_public = true;
        q.mu_pub = PublicCol::const_one(qshp);
        LogUpTableSpec tbl;
        tbl.label = "norm_rslot_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {0U}, "g_idx")),
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {1U}, "t_idx")),
            LookupAffineCol::from_priv(mk_ref("r_inv", 1, T1_NORM_R_INV, tshp)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_norm_grp_2d", 1, T1_M_NORM_GRP, tshp, {0U});
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(5, "s3/lu_norm_rslot", qs, tbl);
    }

    // LU[6]: s4/lu_attn_peak
    {
        const std::vector<uint32_t> qshp = {tier.B_attn, T};
        const std::vector<uint32_t> tshp = {tier.B_attn, Th, T};
        LogUpQuerySpec q;
        q.label = "attn_pk_q";
        q.full_shape = qshp;
        q.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(qshp, {0U}, "h_idx")),
            LookupAffineCol::from_priv(mk_ref("a_pk", 1, T1_ATTN_APK, qshp)),
            LookupAffineCol::from_priv(mk_ref("b_pk", 1, T1_ATTN_BPK, qshp)),
            LookupAffineCol::from_pub(PublicCol::const_one(qshp)),
            LookupAffineCol::from_priv(mk_ref("m_max", 1, T1_ATTN_MMAX, qshp)),
        };
        q.mu_is_public = false;
        q.mu_priv = mk_ref("b_pk_tri", 1, T1_ATTN_BPK_TRI, qshp);

        LogUpTableSpec tbl;
        tbl.label = "attn_pk_t";
        tbl.full_shape = tshp;
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {0U}, "h_idx")),
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {1U}, "a_idx")),
            LookupAffineCol::from_pub(PublicCol::physical_index(tshp, {2U}, "b_idx")),
            LookupAffineCol::from_priv(mk_ref("M_win", 1, T1_ATTN_MWIN, tshp)),
            LookupAffineCol::from_priv(mk_ref("S_qk", 1, T1_ATTN_SQK, tshp)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_attn_peak", 1, T1_M_ATTN_PEAK, tshp);
        const std::array<LogUpQuerySpec, 1> qs = {std::move(q)};
        run_logup(6, "s4/lu_attn_peak", qs, tbl);
    }

    // LU[7]: s5/lu_bus_reads (8 read ports -> d_bus)
    {
        auto mk_rd = [](const char* lbl, uint32_t n, StaticTableIdx addr_st, OnlineTree2Idx fp_t2) {
            LogUpQuerySpec q;
            q.label = lbl;
            q.full_shape = {n};
            q.cols = {
                LookupAffineCol::from_priv(mk_ref(std::string(lbl) + "_a", 0, addr_st, {n})),
                LookupAffineCol::from_priv(mk_ref(std::string(lbl) + "_f", 2, fp_t2, {n}, {}, true)),
            };
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one({n});
            return q;
        };
        const std::array<LogUpQuerySpec, 8> qs = {
            mk_rd("rd_res", tier.N_lin, ST_SRC_RES, T2_RD_RES_LIN),
            mk_rd("rd_norm", tier.B_norm, ST_SRC_NORM, T2_RD_U_NORM),
            mk_rd("rd_rope", tier.B_rope, ST_SRC_ROPE, T2_RD_U_ROPE),
            mk_rd("rd_gate", tier.B_swiglu, ST_SRC_GATE, T2_RD_U_GATE),
            mk_rd("rd_up", tier.B_swiglu, ST_SRC_UP, T2_RD_V_UP),
            mk_rd("rd_q", tier.B_attn, ST_SRC_Q, T2_RD_Q_ATTN),
            mk_rd("rd_k", tier.B_attn, ST_SRC_K, T2_RD_K_ATTN),
            mk_rd("rd_v", tier.B_attn, ST_SRC_V, T2_RD_V_ATTN),
        };
        LogUpTableSpec tbl;
        tbl.label = "bus_rd_t";
        tbl.full_shape = {tier.S_cap};
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index({tier.S_cap}, {}, "s_idx")),
            LookupAffineCol::from_priv(mk_ref("d_bus", 2, T2_D_BUS, {tier.S_cap}, {}, true)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_bus_reads", 1, T1_M_BUS_READS, {tier.S_cap});
        run_logup(7, "s5/lu_bus_reads", qs, tbl);
    }

    // LU[8]: s5/lu_bus_writes (6 write ports + drawer-0 -> d_bus with exact mult ST_ACTIVE_DRAWER!)
    {
        auto mk_wr = [](const char* lbl, uint32_t n, StaticTableIdx addr_st, OnlineTree2Idx fp_t2, StaticTableIdx mu_st) {
            LogUpQuerySpec q;
            q.label = lbl;
            q.full_shape = {n};
            q.cols = {
                LookupAffineCol::from_priv(mk_ref(std::string(lbl) + "_a", 0, addr_st, {n})),
                LookupAffineCol::from_priv(mk_ref(std::string(lbl) + "_f", 2, fp_t2, {n}, {}, true)),
            };
            q.mu_is_public = false;
            q.mu_priv = mk_ref(std::string(lbl) + "_m", 0, mu_st, {n});
            return q;
        };
        LogUpQuerySpec q_d0;
        q_d0.label = "wr_drawer0";
        q_d0.full_shape = {1U};
        q_d0.cols = {
            LookupAffineCol::from_pub(PublicCol::const_fp({1U}, Fp::zero(), "d0_addr")),
            LookupAffineCol::from_pub(PublicCol::const_fp({1U}, Fp::zero(), "d0_val")),
        };
        q_d0.mu_is_public = true;
        q_d0.mu_pub = PublicCol::const_one({1U});

        const std::array<LogUpQuerySpec, 7> qs = {
            mk_wr("wr_emb", tier.B_emb_max, ST_DST_EMB, T2_WR_Y_EMB, ST_IS_REAL_EMB),
            mk_wr("wr_lin", tier.N_lin, ST_DST_LIN, T2_WR_Y_LIN, ST_IS_REAL_LIN),
            mk_wr("wr_norm", tier.B_norm, ST_DST_NORM, T2_WR_Y_NORM, ST_IS_REAL_NORM),
            mk_wr("wr_rope", tier.B_rope, ST_DST_ROPE, T2_WR_Y_ROPE, ST_IS_REAL_ROPE),
            mk_wr("wr_swi", tier.B_swiglu, ST_DST_SWIGLU, T2_WR_Y_SWIGLU, ST_IS_REAL_SWIGLU),
            mk_wr("wr_attn", tier.B_attn, ST_DST_O, T2_WR_O_ATTN, ST_IS_REAL_ATTN),
            std::move(q_d0),
        };
        LogUpTableSpec tbl;
        tbl.label = "bus_wr_t";
        tbl.full_shape = {tier.S_cap};
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index({tier.S_cap}, {}, "s_idx")),
            LookupAffineCol::from_priv(mk_ref("d_bus", 2, T2_D_BUS, {tier.S_cap}, {}, true)),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("active_drawer", 0, ST_ACTIVE_DRAWER, {tier.S_cap});
        run_logup(8, "s5/lu_bus_writes", qs, tbl);
    }

    // LU[9]: s5/lu_fn (All T_fn chunks -> T_fn)
    {
        std::vector<LogUpQuerySpec> qs;
        qs.reserve(plan.fn_plan.num_chunks());
        for (size_t c = 0; c < plan.fn_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.fn_plan.chunk_lens[c]);
            LogUpQuerySpec q;
            q.label = "fn_c" + std::to_string(c);
            q.full_shape = shp;
            q.cols = {
                LookupAffineCol::from_priv(mk_ref("fn_i" + std::to_string(c), 1, plan.t1_fn_idx_base + static_cast<uint32_t>(c), shp)),
                LookupAffineCol::from_priv(mk_ref("fn_v" + std::to_string(c), 1, plan.t1_fn_val_base + static_cast<uint32_t>(c), shp)),
            };
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(shp);
            qs.push_back(std::move(q));
        }
        LogUpTableSpec tbl;
        tbl.label = "T_fn";
        tbl.full_shape = {T_FN_TOTAL_SIZE};
        tbl.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index({T_FN_TOTAL_SIZE}, {}, "fn_idx")),
            LookupAffineCol::from_pub(PublicCol::lut_fn_val()),
        };
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_fn", 1, T1_M_FN, {T_FN_TOTAL_SIZE});
        run_logup(9, "s5/lu_fn", qs, tbl);
    }

    // LU[10]: s5/lu_u12 (All T_u12 chunks -> T_u12)
    {
        std::vector<LogUpQuerySpec> qs;
        qs.reserve(plan.u12_plan.num_chunks());
        for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u12_plan.chunk_lens[c]);
            LogUpQuerySpec q;
            q.label = "u12_c" + std::to_string(c);
            q.full_shape = shp;
            q.cols = {LookupAffineCol::from_priv(mk_ref("u12_" + std::to_string(c), 1, plan.t1_u12_base + static_cast<uint32_t>(c), shp))};
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(shp);
            qs.push_back(std::move(q));
        }
        LogUpTableSpec tbl;
        tbl.label = "T_u12";
        tbl.full_shape = {T_U12_SIZE};
        tbl.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({T_U12_SIZE}, {}, "u12_idx"))};
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_u12", 1, T1_M_U12, {T_U12_SIZE});
        run_logup(10, "s5/lu_u12", qs, tbl);
    }

    // LU[11]: s5/lu_u8 (All T_u8 chunks -> T_u8)
    {
        std::vector<LogUpQuerySpec> qs;
        qs.reserve(plan.u8_plan.num_chunks());
        for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u8_plan.chunk_lens[c]);
            LogUpQuerySpec q;
            q.label = "u8_c" + std::to_string(c);
            q.full_shape = shp;
            q.cols = {LookupAffineCol::from_priv(mk_ref("u8_" + std::to_string(c), 1, plan.t1_u8_base + static_cast<uint32_t>(c), shp))};
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(shp);
            qs.push_back(std::move(q));
        }
        LogUpTableSpec tbl;
        tbl.label = "T_u8";
        tbl.full_shape = {256U};
        tbl.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({256U}, {}, "u8_idx"))};
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_u8", 1, T1_M_U8, {256U});
        run_logup(11, "s5/lu_u8", qs, tbl);
    }

    // LU[12]: s5/lu_u16 (All T_u16 chunks -> T_u16)
    {
        std::vector<LogUpQuerySpec> qs;
        qs.reserve(plan.u16_plan.num_chunks());
        for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u16_plan.chunk_lens[c]);
            LogUpQuerySpec q;
            q.label = "u16_c" + std::to_string(c);
            q.full_shape = shp;
            q.cols = {LookupAffineCol::from_priv(mk_ref("u16_" + std::to_string(c), 1, plan.t1_u16_base + static_cast<uint32_t>(c), shp))};
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(shp);
            qs.push_back(std::move(q));
        }
        LogUpTableSpec tbl;
        tbl.label = "T_u16";
        tbl.full_shape = {T_U16_SIZE};
        tbl.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_u16", 1, T1_M_U16, {T_U16_SIZE});
        run_logup(12, "s5/lu_u16", qs, tbl);
    }

    // Finalize unified 4-tree BAT-sigma + Code-Switch PCS!
    if constexpr (IsProver) {
        proof_inout.pcs_proof = pcs.finalize_and_prove(tr);
    } else {
        pcs.finalize_and_verify(proof_inout.pcs_proof, tr);
    }
}

}  // namespace

// ============================================================================
// 9. Public Prover & Standalone CPU Verifier Entrypoints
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
                                    bool prefer_cuda) {
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::invalid_argument(
            "prove_online_pools: direct online proving on sealed master C_{M,0} (!is_replica) is forbidden");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::invalid_argument("prove_online_pools: replica_cm.max_openings must be >= 2");
    }
    if (replica_cm.tier_id != model.tier.tier_id) {
        throw std::invalid_argument("prove_online_pools: replica_cm.tier_id mismatch with model");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::invalid_argument("prove_online_pools: replica_cm regime/pow_bits mismatch");
    }
    tok.validate_for_tier(model.tier);
    if (!ct_digest_eq_local(tok.compute_digest(), tok.tokenizer_digest) ||
        !ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
        !ct_digest_eq_local(tok.tokenizer_digest, model.tokenizer_digest)) {
        throw std::invalid_argument("prove_online_pools: tokenizer_digest authentication/binding mismatch");
    }
    if (response.empty() || response.size() > model.tier.T_max) {
        throw std::invalid_argument("prove_online_pools: invalid response length");
    }
    tok.validate_online_io(prompt, response, static_cast<uint32_t>(response.size()), model.tier);
    if (!ct_digest_eq_local(static_tree.root(), replica_cm.static_master_root)) {
        throw std::invalid_argument("prove_online_pools: static_tree root does not match replica_cm");
    }
    ARCHZKP_CHECK(bus.has_aux_tables);

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);
    ARCHZKP_CHECK(bus.T == sdims.T && bus.K_pad == sdims.K_pad);

    const auto plan = OnlinePoolPlan::build(model.tier, tok_dims, sdims, replica_cm.max_openings, regime);

    ProverPcsSession pcs(regime, session_seed, prefer_cuda);
    const uint32_t tid0 = pcs.register_tree(&static_tree, &tr);
    ARCHZKP_CHECK(tid0 == 0U);

    // Commit & register Tree 1 (primary online witnesses + packed range/LUT chunks + multiplicities)
    auto t1_out = build_and_commit_tree1(model, tok, bus, prompt, response, plan, online_prf_seed, prefer_cuda);
    const uint32_t tid1 = pcs.register_tree(&t1_out.tree1, &tr);
    ARCHZKP_CHECK(tid1 == 1U);

    // Squeeze Round-1 challenges AFTER Tree 1 root is absorbed
    auto ch = OnlineRoundChallenges::squeeze_round1(model.tier, tok_dims, sdims, tr);

    // Commit & register Tree 2 -> squeeze Round-2 challenges -> commit & register Tree 3
    auto t23_out = build_and_commit_tree2_and_tree3(
        model, tok, bus, t1_out.z_logit_k_i32, plan, ch, online_prf_seed, pcs, tr, prefer_cuda);
    t1_out.z_logit_k_i32.clear();
    t1_out.z_logit_k_i32.shrink_to_fit();

    OnlinePoolsProof prf;
    prf.tree1_root = t1_out.tree1.root();
    prf.tree2_root = t23_out.tree2.root();
    prf.tree3_root = t23_out.tree3.root();
    prf.zc_proofs.resize(NUM_ONLINE_ZEROCHECKS);
    prf.logup_proofs.resize(NUM_ONLINE_LOGUPS);

    run_online_constraints<true>(
        model.tier, tok, sdims, plan, ch, prompt, response, pcs, tr, prf,
        &t1_out.tree1, &t23_out.tree2, &bus);

    return prf;
}

void verify_online_pools(const PublicStaticCommitment& replica_cm,
                         const TokenizerSpec& tok,
                         const std::vector<uint32_t>& prompt,
                         const std::vector<uint32_t>& response,
                         const OnlinePoolsProof& proof,
                         const RegimeParams& regime,
                         Transcript& tr,
                         std::optional<uint32_t> max_new_tokens_opt) {
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::runtime_error(
            "verify_online_pools: rejecting direct online verification on sealed master C_{M,0} (!is_replica)");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::runtime_error("verify_online_pools: rejecting replica_cm with max_openings < 2");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("verify_online_pools: replica_cm regime/pow_bits mismatch");
    }
    const TierConfig tier = TierConfig::get(replica_cm.tier_id);
    tok.validate_for_tier(tier);
    if (!ct_digest_eq_local(tok.compute_digest(), tok.tokenizer_digest) ||
        !ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
        throw std::runtime_error("verify_online_pools: tokenizer_digest authentication/binding mismatch");
    }
    if (response.empty() || response.size() > tier.T_max) {
        throw std::runtime_error("verify_online_pools: invalid response length");
    }
    const uint32_t eff_max_new = max_new_tokens_opt.value_or(static_cast<uint32_t>(response.size()));
    tok.validate_online_io(prompt, response, eff_max_new, tier);
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);

    if (proof.zc_proofs.size() != NUM_ONLINE_ZEROCHECKS) {
        throw std::runtime_error("Verifier: OnlinePoolsProof zc_proofs count mismatch");
    }
    if (proof.logup_proofs.size() != NUM_ONLINE_LOGUPS) {
        throw std::runtime_error("Verifier: OnlinePoolsProof logup_proofs count mismatch");
    }

    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_cm.max_openings, regime);

    VerifierPcsSession pcs(regime);
    const uint32_t tid0 = pcs.register_tree(replica_cm.to_master_tree_commitment(regime), &tr);
    ARCHZKP_CHECK(tid0 == 0U);

    const uint32_t tid1 = pcs.register_tree(MasterTreeCommitment{plan.tree1_layout, proof.tree1_root}, &tr);
    ARCHZKP_CHECK(tid1 == 1U);

    auto ch = OnlineRoundChallenges::squeeze_round1(tier, tok_dims, sdims, tr);

    const uint32_t tid2 = pcs.register_tree(MasterTreeCommitment{plan.tree2_layout, proof.tree2_root}, &tr);
    ARCHZKP_CHECK(tid2 == 2U);

    ch.squeeze_round2(tier, tr);

    const uint32_t tid3 = pcs.register_tree(MasterTreeCommitment{plan.tree3_layout, proof.tree3_root}, &tr);
    ARCHZKP_CHECK(tid3 == 3U);

    OnlinePoolsProof& prf_ref = const_cast<OnlinePoolsProof&>(proof);
    run_online_constraints<false>(
        tier, tok, sdims, plan, ch, prompt, response, pcs, tr, prf_ref,
        nullptr, nullptr, nullptr);
}

}  // namespace archzkp
