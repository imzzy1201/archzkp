#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp {

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
void pools_host_parallel_memcpy(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0ULL) return;
#if defined(_OPENMP)
    if (bytes >= (512ULL << 10)) {
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        const int nt = omp_get_max_threads();
        if (nt > 1) {
#pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int n = omp_get_num_threads();
                const size_t lo = ((bytes * static_cast<size_t>(tid)) / static_cast<size_t>(n)) & ~63ULL;
                const size_t hi = (tid + 1 == n)
                                      ? bytes
                                      : (((bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n)) & ~63ULL);
                if (hi > lo) {
                    std::memcpy(d + lo, s + lo, hi - lo);
                }
            }
            return;
        }
    }
#endif
    std::memcpy(dst, src, bytes);
}
}  // namespace cuda
#endif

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

template <typename VecT>
inline void release_vec(VecT& v) noexcept {
    VecT empty;
    v.swap(empty);
}

inline void trim_host_heap() noexcept {
#if defined(__GLIBC__)
    (void)malloc_trim(0);
#endif
}

template <typename T>
using ZeroInitBuf = HugePageBuffer<T>;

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
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(half); ++i) {
            const size_t ui = static_cast<size_t>(i);
            next[ui] = eq[ui] * om;
            next[ui + half] = eq[ui] * r;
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
    std::string msg("AZKP_ONLINE_TREE_KDF_V1:");
    msg.append(tag);
    return blake2b_256_keyed(
        base,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(msg.data()), msg.size()));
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

// Return a direct zero-copy pointer to contiguous slice [offset .. offset + len) inside
// a committed Fp JointMasterTree's row-major data_fp_ buffer (valid since tables with
// num_elems > k_data start at col_start == 0 and occupy contiguous rows of width k_data).
const Fp* t1_slice_ptr_fp(const JointMasterTree& t1,
                          uint32_t table_id,
                          uint64_t offset,
                          uint64_t len) {
    const auto& lay = t1.layout();
    ARCHZKP_CHECK(!lay.is_ext && table_id < lay.tables.size());
    const auto& ent = lay.tables[table_id];
    ARCHZKP_CHECK(offset + len <= ent.num_elems);

    const auto data = t1.data_fp();
    ARCHZKP_CHECK(lay.m_rows > 0 && data.size() == static_cast<size_t>(lay.m_rows * lay.k_data));
    const uint64_t col_base = (ent.num_elems <= lay.k_data) ? ent.col_start : 0ULL;
    const size_t base = static_cast<size_t>(ent.row_start * lay.k_data + col_base + offset);
    ARCHZKP_CHECK(base + static_cast<size_t>(len) <= data.size());
    return data.data() + base;
}

const ExtField* t2_table_ptr_ext(const JointMasterTree& t2, uint32_t table_id) {
    const auto& lay = t2.layout();
    ARCHZKP_CHECK(lay.is_ext && table_id < lay.tables.size());
    const auto& ent = lay.tables[table_id];
    const auto data = t2.data_ext();
    ARCHZKP_CHECK(lay.m_rows > 0 && data.size() == static_cast<size_t>(lay.m_rows * lay.k_data));
    const uint64_t col_base = (ent.num_elems <= lay.k_data) ? ent.col_start : 0ULL;
    const size_t base = static_cast<size_t>(ent.row_start * lay.k_data + col_base);
    ARCHZKP_CHECK(base + static_cast<size_t>(ent.num_elems) <= data.size());
    return data.data() + base;
}

// Helper: emit SatRoundShift12 relations r[3], r[2], r[1], r[0] in reverse order into a
// GpuPolyBuilder Horner accumulator (matching horner_batch_ext(rels, eta)).
// Uses tmp[0] for y and tmp[1] for d; leaves tmp[2], tmp[3] untouched. Max stack depth <= 6.
template <typename PushAccFn>
void emit_srs12_gpu_prog_rev(GpuPolyBuilder& b,
                             bool& has_acc,
                             ExtField eta,
                             PushAccFn&& push_acc,
                             uint32_t i_ylo,
                             uint32_t i_yhi,
                             uint32_t i_r,
                             uint32_t i_s,
                             uint32_t i_d0,
                             uint32_t i_d1,
                             int32_t i_d2) {
    const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
    const Fp fp_16 = Fp::from_raw_unchecked(kShift16);
    const Fp fp_23 = Fp::from_raw_unchecked(kShift23);
    const Fp fp_23m1 = Fp::from_raw_unchecked(kShift23 - 1ULL);
    const Fp fp_32 = Fp::from_raw_unchecked(kShift32);
    const Fp fp_2048 = Fp::from_raw_unchecked(2048ULL);
    const Fp fp_4096 = Fp::from_raw_unchecked(4096ULL);

    // tmp[0] = y = y_lo + 2^16 * y_hi - 2^23
    b.load_priv(i_ylo).load_priv(i_yhi).scale_fp(fp_16).add().add_fp(-fp_23).store_tmp(0U);
    // tmp[1] = d = d0 + 2^16 * d1 (+ 2^32 * d2)
    b.load_priv(i_d0).load_priv(i_d1).scale_fp(fp_16).add();
    if (i_d2 >= 0) {
        b.load_priv(static_cast<uint32_t>(i_d2)).scale_fp(fp_32).add();
    }
    b.store_tmp(1U);

    // r[3] = s * d * (y + 2^23)
    b.load_priv(i_s).load_tmp(1U).mul().load_tmp(0U).add_fp(fp_23).mul();
    if (has_acc) {
        b.horner_step(eta);
    } else {
        has_acc = true;
    }

    // r[2] = (1 - s) * d * (2^23 - 1 - y)
    b.load_priv(i_s).one_minus().load_tmp(1U).mul().const_fp(fp_23m1).load_tmp(0U).sub().mul();
    b.horner_step(eta);

    // r[1] = acc_in + 2048 - (4096 * (y + (1 - 2*s)*d) + r)
    push_acc(b);
    b.add_fp(fp_2048);
    b.load_tmp(0U)
        .const_fp(Fp::one())
        .load_priv(i_s)
        .scale_fp(fp_2)
        .sub()
        .load_tmp(1U)
        .mul()
        .add()
        .scale_fp(fp_4096)
        .load_priv(i_r)
        .add()
        .sub();
    b.horner_step(eta);

    // r[0] = s * (1 - s)
    b.load_priv(i_s).dup().one_minus().mul();
    b.horner_step(eta);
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

[[maybe_unused]] std::vector<ExtField> fold_w_packed_1axis(const StaticModelBundle& model,
                                          std::span<const ExtField> alpha_c,
                                          bool prefer_cuda) {
    const uint32_t R = model.tier.R_cap;
    const uint32_t D = model.tier.D;
    const auto eq_c = build_eq_table_local(alpha_c);
    std::vector<ExtField> out(static_cast<size_t>(R) * D, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && static_cast<uint64_t>(R) * D >= 4096ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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

[[maybe_unused]] std::vector<ExtField> fold_w_packed_2axis(const StaticModelBundle& model,
                                          std::span<const ExtField> alpha_k,
                                          std::span<const ExtField> alpha_c,
                                          bool prefer_cuda) {
    const uint32_t R = model.tier.R_cap;
    const uint32_t D = model.tier.D;
    const auto eq_k = build_eq_table_local(alpha_k);
    const auto eq_c = build_eq_table_local(alpha_c);
    std::vector<ExtField> out(R, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && static_cast<uint64_t>(R) * D >= 4096ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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

[[maybe_unused]] std::vector<ExtField> fold_i32_b(std::span<const int32_t> src,
                                 uint32_t A,
                                 uint32_t B,
                                 uint32_t C,
                                 std::span<const ExtField> eq_b,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(static_cast<size_t>(A) * C, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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
                                 std::span<const ExtField> eq_c,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(static_cast<size_t>(A) * B, ExtField::zero());
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
        cuda::cuda_auth_fold_i64_c(src, A, B, C, eq_c, out);
        return out;
    }
#else
    (void)prefer_cuda;
#endif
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

[[maybe_unused]] std::vector<ExtField> fold_ext_b(std::span<const ExtField> src,
                                 uint32_t A,
                                 uint32_t B,
                                 std::span<const ExtField> eq_b,
                                 bool prefer_cuda) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B);
    std::vector<ExtField> out(A, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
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

[[maybe_unused]] void accumulate_hist_fp(std::span<const Fp> values,
                        uint32_t num_bins,
                        std::span<uint64_t> counts,
                        bool prefer_cuda) {
    ARCHZKP_CHECK(counts.size() == num_bins);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && values.size() >= 65536ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
        cuda::cuda_accumulate_histogram_fp(values, num_bins, counts);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    const size_t n = values.size();
#if defined(_OPENMP)
    if (n >= 65536ULL) {
        std::atomic<int> oob{0};
        const int max_t = omp_get_max_threads();
        const int n_threads = (num_bins > 65536U) ? std::min(max_t, 16) : max_t;
        const bool is_pow2 = (num_bins != 0U) && ((num_bins & (num_bins - 1U)) == 0U);
        const uint64_t hi_mask = ~(static_cast<uint64_t>(num_bins) - 1ULL);
        if (n <= 0xFFFFFFFFULL) {
#pragma omp parallel num_threads(n_threads)
            {
                std::vector<uint32_t> local(num_bins, 0U);
                uint32_t* loc = local.data();
                const Fp* vals = values.data();
                int local_oob = 0;
                if (is_pow2) {
                    const int64_t n4 = static_cast<int64_t>(n & ~size_t(3));
#pragma omp for schedule(static) nowait
                    for (int64_t i = 0; i < n4; i += 4) {
                        const uint64_t v0 = vals[i].v;
                        const uint64_t v1 = vals[i + 1].v;
                        const uint64_t v2 = vals[i + 2].v;
                        const uint64_t v3 = vals[i + 3].v;
                        if (((v0 | v1 | v2 | v3) & hi_mask) != 0ULL) {
                            local_oob = 1;
                        } else {
                            loc[v0] += 1U;
                            loc[v1] += 1U;
                            loc[v2] += 1U;
                            loc[v3] += 1U;
                        }
                    }
#pragma omp single nowait
                    {
                        for (size_t i = static_cast<size_t>(n4); i < n; ++i) {
                            const uint64_t v = vals[i].v;
                            if (v >= num_bins) {
                                local_oob = 1;
                            } else {
                                loc[v] += 1U;
                            }
                        }
                    }
                } else {
#pragma omp for schedule(static) nowait
                    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                        const uint64_t v = vals[static_cast<size_t>(i)].v;
                        if (v >= num_bins) {
                            local_oob = 1;
                        } else {
                            loc[static_cast<size_t>(v)] += 1U;
                        }
                    }
                }
                if (local_oob != 0) {
                    oob.store(1, std::memory_order_relaxed);
                }
#pragma omp critical
                {
                    for (uint32_t b = 0U; b < num_bins; ++b) {
                        counts[b] += static_cast<uint64_t>(loc[b]);
                    }
                }
            }
        } else {
#pragma omp parallel num_threads(n_threads)
            {
                std::vector<uint64_t> local(num_bins, 0ULL);
                uint64_t* loc = local.data();
                const Fp* vals = values.data();
                int local_oob = 0;
                if (is_pow2) {
                    const int64_t n4 = static_cast<int64_t>(n & ~size_t(3));
#pragma omp for schedule(static) nowait
                    for (int64_t i = 0; i < n4; i += 4) {
                        const uint64_t v0 = vals[i].v;
                        const uint64_t v1 = vals[i + 1].v;
                        const uint64_t v2 = vals[i + 2].v;
                        const uint64_t v3 = vals[i + 3].v;
                        if (((v0 | v1 | v2 | v3) & hi_mask) != 0ULL) {
                            local_oob = 1;
                        } else {
                            loc[v0] += 1ULL;
                            loc[v1] += 1ULL;
                            loc[v2] += 1ULL;
                            loc[v3] += 1ULL;
                        }
                    }
#pragma omp single nowait
                    {
                        for (size_t i = static_cast<size_t>(n4); i < n; ++i) {
                            const uint64_t v = vals[i].v;
                            if (v >= num_bins) {
                                local_oob = 1;
                            } else {
                                loc[v] += 1ULL;
                            }
                        }
                    }
                } else {
#pragma omp for schedule(static) nowait
                    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                        const uint64_t v = vals[static_cast<size_t>(i)].v;
                        if (v >= num_bins) {
                            local_oob = 1;
                        } else {
                            loc[static_cast<size_t>(v)] += 1ULL;
                        }
                    }
                }
                if (local_oob != 0) {
                    oob.store(1, std::memory_order_relaxed);
                }
#pragma omp critical
                {
                    for (uint32_t b = 0U; b < num_bins; ++b) {
                        counts[b] += loc[b];
                    }
                }
            }
        }
        if (oob.load(std::memory_order_relaxed) != 0) {
            throw std::runtime_error("Range/LUT witness value exceeds table domain in accumulate_hist_fp");
        }
        return;
    }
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

    static_assert(Fp::zero().v == 0ULL && sizeof(Fp) == sizeof(uint64_t), "Fp zero representation");

    // Allocate ONE demand-zeroed hugepage-backed matrix [m_rows * k_data] directly and point every
    // logical Tree 1 table straight into its final contiguous slice in `packed`!
    // Moves `packed` into JointMasterTree::commit_fp_owned with ZERO duplicate 18 GiB allocation or memcpy!
    const size_t t1_k_data = static_cast<size_t>(plan.tree1_layout.k_data);
    HugePageBuffer<Fp> packed(static_cast<size_t>(plan.tree1_layout.m_rows) * t1_k_data);
    std::vector<std::span<Fp>> tables(plan.t1_total_tables);
    for (uint32_t id = 0U; id < plan.t1_total_tables; ++id) {
        const auto& e = plan.tree1_layout.tables[id];
        const size_t off = static_cast<size_t>(e.row_start) * t1_k_data + static_cast<size_t>(e.col_start);
        tables[id] = std::span<Fp>(packed.data() + off, static_cast<size_t>(e.num_elems));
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

    auto copy_i32_to_fp = [&](const std::vector<int32_t>& src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
        const size_t n = src.size();
        const int32_t* sp = src.data();
        Fp* dp = dst.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384ULL)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dp[static_cast<size_t>(i)] = Fp::from_signed(sp[static_cast<size_t>(i)]);
        }
    };
    auto copy_i64_to_fp = [&](const std::vector<int64_t>& src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
        const size_t n = src.size();
        const int64_t* sp = src.data();
        Fp* dp = dst.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384ULL)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dp[static_cast<size_t>(i)] = Fp::from_signed(sp[static_cast<size_t>(i)]);
        }
    };
    auto copy_u32_to_fp = [&](const std::vector<uint32_t>& src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
        const size_t n = src.size();
        const uint32_t* sp = src.data();
        Fp* dp = dst.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384ULL)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dp[static_cast<size_t>(i)] = Fp::from_raw_unchecked(sp[static_cast<size_t>(i)]);
        }
    };
    auto copy_u64_to_fp = [&](const std::vector<uint64_t>& src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
        const size_t n = src.size();
        const uint64_t* sp = src.data();
        Fp* dp = dst.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 16384ULL)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            dp[static_cast<size_t>(i)] = Fp(sp[static_cast<size_t>(i)]);
        }
    };

    // Fused range/LUT histograms accumulated directly in-register during witness generation!
    // Eliminates the separate 13.1 GiB histogram re-read & PCIe H2D upload pass completely.
    std::vector<uint64_t> hist_u16(T_U16_SIZE, 0ULL);
    std::vector<uint64_t> hist_u12(T_U12_SIZE, 0ULL);
    std::vector<uint64_t> hist_u8(256U, 0ULL);
    std::vector<uint64_t> hist_fn(T_FN_TOTAL_SIZE, 0ULL);

    // Account for untouched zero-padded power-of-2 tails of every packed chunk.
    for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
        hist_u16[0] += plan.u16_plan.chunk_lens[c] - plan.u16_plan.chunk_used[c];
    }
    for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
        hist_u12[0] += plan.u12_plan.chunk_lens[c] - plan.u12_plan.chunk_used[c];
    }
    for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
        hist_u8[0] += plan.u8_plan.chunk_lens[c] - plan.u8_plan.chunk_used[c];
    }
    for (size_t c = 0; c < plan.fn_plan.num_chunks(); ++c) {
        hist_fn[0] += plan.fn_plan.chunk_lens[c] - plan.fn_plan.chunk_used[c];
    }

    auto merge_hist = [](std::vector<uint64_t>& dst, const std::vector<uint64_t>& src, size_t dst_off = 0ULL) {
        const size_t n = src.size();
        for (size_t b = 0; b < n; ++b) {
            dst[dst_off + b] += src[b];
        }
    };

    // --- Step 1: Global Bus, EmbedPool & Output-Only K_pad Greedy ---
    copy_i32_to_fp(bus.X, tables[T1_X]);
    copy_u32_to_fp(bus.wid_emb, tables[T1_WID_EMB]);
    copy_i32_to_fp(bus.Y_emb, tables[T1_Y_EMB]);

    out.z_logit_k_i32.assign(static_cast<size_t>(K_pad) * V_pad, 0);
    Fp* dg_l0_p = u16_ptr(U16_GREEDY_DG_L0);
    Fp* dg_l1_p = u8_ptr(U8_GREEDY_DG_L1);
    {
        for (uint32_t k = 0; k < R_len; ++k) {
            const uint32_t t_pos = P_len - 1U + k;
            tables[T1_Z_STAR_K][k] = Fp::from_signed(bus.z_star[t_pos]);
        }
        const size_t rv_tot = static_cast<size_t>(R_len) * V_pad;
        const uint64_t pad_tail = static_cast<uint64_t>(K_pad - R_len) * V_pad;
        hist_u16[0] += pad_tail;
        hist_u8[0] += pad_tail;

        std::atomic<int> greedy_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (rv_tot >= 16384ULL)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            uint64_t z_u16 = 0ULL;
            int loc_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(rv_tot); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t k = static_cast<uint32_t>(uidx / V_pad);
                const uint32_t v = static_cast<uint32_t>(uidx - static_cast<size_t>(k) * V_pad);
                const size_t src_pos = static_cast<size_t>(P_len - 1U + k) * V_pad + v;
                const int32_t zv = bus.Z_logit[src_pos];
                out.z_logit_k_i32[uidx] = zv;
                tables[T1_Z_LOGIT_K][uidx] = Fp::from_signed(zv);
                const int64_t dg = bus.delta_greedy[src_pos];
                if (dg < 0LL || dg >= (1LL << 24)) {
                    loc_err = 1;
                } else {
                    const uint64_t udg = static_cast<uint64_t>(dg);
                    const uint64_t l0 = udg & 0xFFFFULL;
                    const uint64_t l1 = (udg >> 16) & 0xFFULL;
                    dg_l0_p[uidx] = Fp::from_raw_unchecked(l0);
                    dg_l1_p[uidx] = Fp::from_raw_unchecked(l1);
                    if (l0 == 0ULL) ++z_u16;
                    else ++loc_u16[l0];
                    ++loc_u8[l1];
                }
            }
            if (loc_err != 0) greedy_err.store(1, std::memory_order_relaxed);
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u8, loc_u8);
            }
        }
        ARCHZKP_CHECK(greedy_err.load(std::memory_order_relaxed) == 0);
    }

    // --- Step 2: LinearPool (Cache-Blocked OpenMP + Fused U16/U12/U8 Histograms) ---
    copy_i32_to_fp(bus.Res_lin, tables[T1_RES_LIN]);
    {
        const size_t n = bus.Acc_lin.size();
        const int64_t* acc_src = bus.Acc_lin.data();
        const int64_t* z_src = bus.Z_lin.data();
        Fp* acc_fp = tables[T1_ACC_LIN].data();
        Fp* q_ylo = u16_ptr(U16_LIN_Q_YLO);
        Fp* q_yhi = u8_ptr(U8_LIN_Q_YHI);
        Fp* q_r = u12_ptr(U12_LIN_Q_R);
        Fp* q_s = tables[T1_LIN_Q_S].data();
        Fp* q_d0 = u16_ptr(U16_LIN_Q_D0);
        Fp* q_d1 = u16_ptr(U16_LIN_Q_D1);
        Fp* q_d2 = u16_ptr(U16_LIN_Q_D2);
        Fp* y_lo = u16_ptr(U16_LIN_Y_LO);
        Fp* y_hi = u8_ptr(U8_LIN_Y_HI);
        Fp* y_s = tables[T1_LIN_Y_S].data();
        Fp* y_d0 = u16_ptr(U16_LIN_Y_D0);
        Fp* y_d1 = u16_ptr(U16_LIN_Y_D1);

        constexpr size_t kBlk = 256ULL;
        const size_t n_blks = (n + kBlk - 1ULL) / kBlk;
#if defined(_OPENMP)
#pragma omp parallel if (n >= 16384ULL)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u12(T_U12_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            uint64_t z_u16 = 0ULL;
            Fp b_afp[kBlk], b_qylo[kBlk], b_qyhi[kBlk], b_qr[kBlk], b_qs[kBlk];
            Fp b_qd0[kBlk], b_qd1[kBlk], b_qd2[kBlk];
            Fp b_ylo[kBlk], b_yhi[kBlk], b_ys[kBlk], b_yd0[kBlk], b_yd1[kBlk];

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blks); ++bi) {
                const size_t base = static_cast<size_t>(bi) * kBlk;
                const size_t cnt = std::min<size_t>(kBlk, n - base);
                for (size_t j = 0; j < cnt; ++j) {
                    const size_t ui = base + j;
                    const int64_t acc = acc_src[ui];
                    b_afp[j] = Fp::from_signed(acc);
                    sat_round_shift12_elem(acc, b_qylo[j], b_qyhi[j], b_qr[j],
                                           b_qs[j], b_qd0[j], b_qd1[j], b_qd2[j]);
                    ++loc_u16[b_qylo[j].v];
                    ++loc_u8[b_qyhi[j].v];
                    ++loc_u12[b_qr[j].v];
                    if ((b_qd0[j].v | b_qd1[j].v | b_qd2[j].v) == 0ULL) {
                        z_u16 += 3ULL;
                    } else {
                        ++loc_u16[b_qd0[j].v];
                        ++loc_u16[b_qd1[j].v];
                        ++loc_u16[b_qd2[j].v];
                    }

                    clamp_int24_elem(z_src[ui], b_ylo[j], b_yhi[j], b_ys[j], b_yd0[j], b_yd1[j]);
                    ++loc_u16[b_ylo[j].v];
                    ++loc_u8[b_yhi[j].v];
                    if ((b_yd0[j].v | b_yd1[j].v) == 0ULL) {
                        z_u16 += 2ULL;
                    } else {
                        ++loc_u16[b_yd0[j].v];
                        ++loc_u16[b_yd1[j].v];
                    }
                }
                const size_t bytes = cnt * sizeof(Fp);
                std::memcpy(acc_fp + base, b_afp, bytes);
                std::memcpy(q_ylo + base, b_qylo, bytes);
                std::memcpy(q_yhi + base, b_qyhi, bytes);
                std::memcpy(q_r + base, b_qr, bytes);
                std::memcpy(q_s + base, b_qs, bytes);
                std::memcpy(q_d0 + base, b_qd0, bytes);
                std::memcpy(q_d1 + base, b_qd1, bytes);
                std::memcpy(q_d2 + base, b_qd2, bytes);
                std::memcpy(y_lo + base, b_ylo, bytes);
                std::memcpy(y_hi + base, b_yhi, bytes);
                std::memcpy(y_s + base, b_ys, bytes);
                std::memcpy(y_d0 + base, b_yd0, bytes);
                std::memcpy(y_d1 + base, b_yd1, bytes);
            }
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u12, loc_u12);
                merge_hist(hist_u8, loc_u8);
            }
        }
    }

    // --- Step 3A: RMSNorm (Cache-Blocked OpenMP + Fused Histograms) ---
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

        std::atomic<int> norm2_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (g2 >= 4096ULL)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            int loc_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(g2); ++ii) {
                const size_t i = static_cast<size_t>(ii);
                const uint64_t Sig = bus.Sigma_grp[i];
                const uint64_t sg = bus.sigma_grp[i];
                const uint64_t hh = bus.h_half[i];
                const uint64_t ri = bus.r_inv[i];
                const uint64_t rm = bus.rem_inv[i];
                if (sg < 1ULL || sg >= kShift32) {
                    loc_err = 1;
                    continue;
                }
                const uint64_t sgm = sg - 1ULL;
                const uint64_t rs = Sig - sg * sg;
                const uint64_t gs = 2ULL * sg - rs;
                if (rm >= sg || ri >= kShift32 || rs >= kShift32 || gs >= kShift32) {
                    loc_err = 1;
                    continue;
                }
                const uint64_t gi = sg - 1ULL - rm;

                auto put16 = [&](Fp* p0, Fp* p1, uint64_t v) {
                    const uint64_t l0 = v & 0xFFFFULL;
                    const uint64_t l1 = (v >> 16) & 0xFFFFULL;
                    p0[i] = Fp::from_raw_unchecked(l0);
                    p1[i] = Fp::from_raw_unchecked(l1);
                    ++loc_u16[l0];
                    ++loc_u16[l1];
                };
                put16(sg0, sg1, sg);
                put16(sgm0, sgm1, sgm);
                put16(rs0, rs1, rs);
                put16(gs0, gs1, gs);
                put16(hh0, hh1, hh);
                put16(ri0, ri1, ri);
                put16(rm0, rm1, rm);
                put16(gi0, gi1, gi);
            }
            if (loc_err != 0) norm2_err.store(1, std::memory_order_relaxed);
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
            }
        }
        ARCHZKP_CHECK(norm2_err.load(std::memory_order_relaxed) == 0);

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

        std::atomic<int> norm3_err{0};
        constexpr size_t kBlk = 256ULL;
#if defined(_OPENMP)
#pragma omp parallel if (tier.B_norm >= 16U)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u12(T_U12_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            uint64_t z_u16 = 0ULL;
            int loc_err = 0;
            Fp b0[kBlk], b1[kBlk], b2[kBlk], b3[kBlk], b4[kBlk], b5[kBlk], b6[kBlk];
            Fp b7[kBlk], b8[kBlk], b9[kBlk], b10[kBlk], b11[kBlk], b12[kBlk];

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t u_i = 0; u_i < static_cast<int64_t>(tier.B_norm); ++u_i) {
                const uint32_t u = static_cast<uint32_t>(u_i);
                const int32_t* gam = model.gamma.data() + static_cast<size_t>(u) * D;
                for (uint32_t t = 0; t < T; ++t) {
                    const int64_t rsl = static_cast<int64_t>(bus.r_slot[static_cast<size_t>(u) * T + t]);
                    const size_t row_base = (static_cast<size_t>(u) * T + t) * D;
                    for (uint32_t c0 = 0; c0 < D; c0 += static_cast<uint32_t>(kBlk)) {
                        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(kBlk), D - c0);
                        const size_t base = row_base + c0;
                        for (uint32_t j = 0; j < cnt; ++j) {
                            const size_t idx = base + j;
                            const int64_t acc_nm = static_cast<int64_t>(bus.U_eff[idx]) * rsl;
                            sat_round_shift12_elem(acc_nm, b0[j], b1[j], b2[j], b3[j], b4[j], b5[j], b6[j]);
                            ++loc_u16[b0[j].v];
                            ++loc_u8[b1[j].v];
                            ++loc_u12[b2[j].v];
                            if ((b4[j].v | b5[j].v | b6[j].v) == 0ULL) {
                                z_u16 += 3ULL;
                            } else {
                                ++loc_u16[b4[j].v];
                                ++loc_u16[b5[j].v];
                                ++loc_u16[b6[j].v];
                            }

                            const int64_t acc_yn =
                                static_cast<int64_t>(bus.N_mid[idx]) * static_cast<int64_t>(gam[c0 + j]);
                            Fp yn_d2_dummy;
                            sat_round_shift12_elem(acc_yn, b7[j], b8[j], b9[j], b10[j], b11[j], b12[j], yn_d2_dummy);
                            if (!yn_d2_dummy.is_zero()) loc_err = 1;
                            ++loc_u16[b7[j].v];
                            ++loc_u8[b8[j].v];
                            ++loc_u12[b9[j].v];
                            if ((b11[j].v | b12[j].v) == 0ULL) {
                                z_u16 += 2ULL;
                            } else {
                                ++loc_u16[b11[j].v];
                                ++loc_u16[b12[j].v];
                            }
                        }
                        const size_t bytes = static_cast<size_t>(cnt) * sizeof(Fp);
                        std::memcpy(nm_ylo + base, b0, bytes);
                        std::memcpy(nm_yhi + base, b1, bytes);
                        std::memcpy(nm_r + base, b2, bytes);
                        std::memcpy(nm_s + base, b3, bytes);
                        std::memcpy(nm_d0 + base, b4, bytes);
                        std::memcpy(nm_d1 + base, b5, bytes);
                        std::memcpy(nm_d2 + base, b6, bytes);
                        std::memcpy(yn_ylo + base, b7, bytes);
                        std::memcpy(yn_yhi + base, b8, bytes);
                        std::memcpy(yn_r + base, b9, bytes);
                        std::memcpy(yn_s + base, b10, bytes);
                        std::memcpy(yn_d0 + base, b11, bytes);
                        std::memcpy(yn_d1 + base, b12, bytes);
                    }
                }
            }
            if (loc_err != 0) norm3_err.store(1, std::memory_order_relaxed);
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u12, loc_u12);
                merge_hist(hist_u8, loc_u8);
            }
        }
        ARCHZKP_CHECK(norm3_err.load(std::memory_order_relaxed) == 0);
    }

    // --- Step 3B: RoPE (LSB-Parity Optimization #11 + Fused Histograms) ---
    copy_i32_to_fp(bus.U_rope, tables[T1_U_ROPE]);
    {
        Fp* yr_lo = u16_ptr(U16_ROPE_Y_LO);
        Fp* yr_hi = u8_ptr(U8_ROPE_Y_HI);
        const size_t r3 = static_cast<size_t>(tier.B_rope) * T * D;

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

        std::atomic<int> rope_err{0};
        constexpr size_t kBlk = 128ULL;
#if defined(_OPENMP)
#pragma omp parallel if (r3 >= 16384ULL)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u12(T_U12_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            std::vector<uint64_t> loc_cos(T_FN_COS_SIZE, 0ULL);
            std::vector<uint64_t> loc_sin(T_FN_SIN_SIZE, 0ULL);
            uint64_t z_u16 = 0ULL;
            int loc_err = 0;

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(r3); ++i) {
                const uint64_t y_u24 =
                    static_cast<uint64_t>(static_cast<int64_t>(bus.Y_rope[static_cast<size_t>(i)]) + INT24_MAX + 1LL);
                const uint64_t lo = y_u24 & 0xFFFFULL;
                const uint64_t hi = (y_u24 >> 16) & 0xFFULL;
                yr_lo[i] = Fp::from_raw_unchecked(lo);
                yr_hi[i] = Fp::from_raw_unchecked(hi);
                ++loc_u16[lo];
                ++loc_u8[hi];
            }

            Fp o_qlo[kBlk], o_qhi[kBlk], o_phi[kBlk], o_lo[kBlk];
            Fp o_crlo[kBlk], o_crhi[kBlk], o_srlo[kBlk], o_srhi[kBlk];
            Fp o_rc[kBlk], o_rs[kBlk], o_yes[kBlk], o_yed0[kBlk], o_yed1[kBlk], o_rye[kBlk];
            Fp o_yos[kBlk], o_yod0[kBlk], o_yod1[kBlk], o_ryo[kBlk];
            Fp o_ci[kBlk], o_cv[kBlk], o_si[kBlk], o_sv[kBlk];

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t u_i = 0; u_i < static_cast<int64_t>(tier.B_rope); ++u_i) {
                const uint32_t u = static_cast<uint32_t>(u_i);
                const int64_t amp = static_cast<int64_t>(model.rope_amp[u]);
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t base_h = (static_cast<size_t>(u) * T + t) * Dh;
                    const size_t base_d = (static_cast<size_t>(u) * T + t) * D;
                    for (uint32_t m0 = 0; m0 < Dh; m0 += static_cast<uint32_t>(kBlk)) {
                        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(kBlk), Dh - m0);
                        for (uint32_t j = 0; j < cnt; ++j) {
                            const uint32_t m = m0 + j;
                            const size_t ih = base_h + m;
                            const uint32_t qr = bus.q_rot[ih];
                            const uint32_t pr = bus.phi_rot[ih];
                            const uint32_t lr = bus.lo_rot[ih];
                            if (qr >= (1U << 24) || pr >= T_FN_COS_SIZE || lr >= T_U16_SIZE) {
                                loc_err = 1;
                                continue;
                            }
                            const uint64_t qlo_v = qr & 0xFFFFULL;
                            const uint64_t qhi_v = (qr >> 16) & 0xFFULL;
                            o_qlo[j] = Fp::from_raw_unchecked(qlo_v);
                            o_qhi[j] = Fp::from_raw_unchecked(qhi_v);
                            o_phi[j] = Fp::from_raw_unchecked(pr);
                            o_lo[j] = Fp::from_raw_unchecked(lr);
                            ++loc_u16[qlo_v];
                            ++loc_u8[qhi_v];
                            ++loc_u16[pr];
                            ++loc_u16[lr];

                            o_ci[j] = Fp::from_raw_unchecked(T_FN_COS_OFFSET + pr);
                            o_cv[j] = Fp::from_signed(bus.c_raw[ih]);
                            o_si[j] = Fp::from_raw_unchecked(T_FN_SIN_OFFSET + pr);
                            o_sv[j] = Fp::from_signed(bus.s_raw[ih]);
                            ++loc_cos[pr];
                            ++loc_sin[pr];

                            const int64_t acc_c = static_cast<int64_t>(bus.c_raw[ih]) * amp + Q12_HALF;
                            const int64_t cr = acc_c >> Q12_SHIFT;
                            const uint64_t rc = static_cast<uint64_t>(acc_c - (cr << Q12_SHIFT));
                            if (cr != bus.c_rot[ih] || cr < -65536LL || cr > 65535LL) loc_err = 2;
                            const uint64_t cr_sh = static_cast<uint64_t>(cr + 65536LL);
                            const uint64_t crlo_v = cr_sh & 0xFFFFULL;
                            o_crlo[j] = Fp::from_raw_unchecked(crlo_v);
                            o_crhi[j] = Fp::from_raw_unchecked((cr_sh >> 16) & 1ULL);
                            o_rc[j] = Fp::from_raw_unchecked(rc);
                            ++loc_u16[crlo_v];
                            ++loc_u12[rc];

                            const int64_t acc_s = static_cast<int64_t>(bus.s_raw[ih]) * amp + Q12_HALF;
                            const int64_t sr = acc_s >> Q12_SHIFT;
                            const uint64_t rs = static_cast<uint64_t>(acc_s - (sr << Q12_SHIFT));
                            if (sr != bus.s_rot[ih] || sr < -65536LL || sr > 65535LL) loc_err = 3;
                            const uint64_t sr_sh = static_cast<uint64_t>(sr + 65536LL);
                            const uint64_t srlo_v = sr_sh & 0xFFFFULL;
                            o_srlo[j] = Fp::from_raw_unchecked(srlo_v);
                            o_srhi[j] = Fp::from_raw_unchecked((sr_sh >> 16) & 1ULL);
                            o_rs[j] = Fp::from_raw_unchecked(rs);
                            ++loc_u16[srlo_v];
                            ++loc_u12[rs];

                            const int64_t ue = static_cast<int64_t>(bus.U_rope[base_d + 2U * m]);
                            const int64_t uo = static_cast<int64_t>(bus.U_rope[base_d + 2U * m + 1U]);
                            Fp dum_lo, dum_hi, dum_d2;
                            sat_round_shift12_elem(ue * cr - uo * sr, dum_lo, dum_hi, o_rye[j],
                                                   o_yes[j], o_yed0[j], o_yed1[j], dum_d2);
                            if (!dum_d2.is_zero()) loc_err = 4;
                            ++loc_u12[o_rye[j].v];
                            if ((o_yed0[j].v | o_yed1[j].v) == 0ULL) z_u16 += 2ULL;
                            else { ++loc_u16[o_yed0[j].v]; ++loc_u16[o_yed1[j].v]; }

                            sat_round_shift12_elem(ue * sr + uo * cr, dum_lo, dum_hi, o_ryo[j],
                                                   o_yos[j], o_yod0[j], o_yod1[j], dum_d2);
                            if (!dum_d2.is_zero()) loc_err = 5;
                            ++loc_u12[o_ryo[j].v];
                            if ((o_yod0[j].v | o_yod1[j].v) == 0ULL) z_u16 += 2ULL;
                            else { ++loc_u16[o_yod0[j].v]; ++loc_u16[o_yod1[j].v]; }
                        }
                        const size_t dst_off = base_h + m0;
                        const size_t bytes = static_cast<size_t>(cnt) * sizeof(Fp);
                        std::memcpy(qrot_lo + dst_off, o_qlo, bytes);
                        std::memcpy(qrot_hi + dst_off, o_qhi, bytes);
                        std::memcpy(phi_p + dst_off, o_phi, bytes);
                        std::memcpy(lo_p + dst_off, o_lo, bytes);
                        std::memcpy(cr_lo + dst_off, o_crlo, bytes);
                        std::memcpy(cr_hi + dst_off, o_crhi, bytes);
                        std::memcpy(sr_lo + dst_off, o_srlo, bytes);
                        std::memcpy(sr_hi + dst_off, o_srhi, bytes);
                        std::memcpy(r_crot + dst_off, o_rc, bytes);
                        std::memcpy(r_srot + dst_off, o_rs, bytes);
                        std::memcpy(ye_s + dst_off, o_yes, bytes);
                        std::memcpy(ye_d0 + dst_off, o_yed0, bytes);
                        std::memcpy(ye_d1 + dst_off, o_yed1, bytes);
                        std::memcpy(r_ye + dst_off, o_rye, bytes);
                        std::memcpy(yo_s + dst_off, o_yos, bytes);
                        std::memcpy(yo_d0 + dst_off, o_yod0, bytes);
                        std::memcpy(yo_d1 + dst_off, o_yod1, bytes);
                        std::memcpy(r_yo + dst_off, o_ryo, bytes);
                        std::memcpy(cos_idx + dst_off, o_ci, bytes);
                        std::memcpy(cos_val + dst_off, o_cv, bytes);
                        std::memcpy(sin_idx + dst_off, o_si, bytes);
                        std::memcpy(sin_val + dst_off, o_sv, bytes);
                    }
                }
            }
            if (loc_err != 0) rope_err.store(loc_err, std::memory_order_relaxed);
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u12, loc_u12);
                merge_hist(hist_u8, loc_u8);
                merge_hist(hist_fn, loc_cos, T_FN_COS_OFFSET);
                merge_hist(hist_fn, loc_sin, T_FN_SIN_OFFSET);
            }
        }
        ARCHZKP_CHECK(rope_err.load(std::memory_order_relaxed) == 0);
    }

    // --- Step 3C: SwiGLU (Cache-Blocked OpenMP + Fused Histograms) ---
    {
        const size_t n = bus.U_gate.size();
        Fp* ug_fp = tables[T1_U_GATE].data();
        Fp* vu_fp = tables[T1_V_UP].data();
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

        std::atomic<int> swi_err{0};
        constexpr size_t kBlk = 128ULL;
        const size_t n_blks = (n + kBlk - 1ULL) / kBlk;
#if defined(_OPENMP)
#pragma omp parallel if (n >= 16384ULL)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u12(T_U12_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            std::vector<uint64_t> loc_silu(T_FN_SILU_SIZE, 0ULL);
            uint64_t z_u16 = 0ULL;
            int loc_err = 0;

            Fp o_ug[kBlk], o_vu[kBlk], o_xlo[kBlk], o_xhi[kBlk], o_sn[kBlk], o_sp[kBlk];
            Fp o_sd0[kBlk], o_sd1[kBlk], o_fi[kBlk], o_fv[kBlk];
            Fp o_ylo[kBlk], o_yhi[kBlk], o_rp[kBlk], o_ys[kBlk], o_d0[kBlk], o_d1[kBlk], o_d2[kBlk];

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blks); ++bi) {
                const size_t base = static_cast<size_t>(bi) * kBlk;
                const size_t cnt = std::min<size_t>(kBlk, n - base);
                for (size_t j = 0; j < cnt; ++j) {
                    const size_t ui = base + j;
                    const int32_t g = bus.U_gate[ui];
                    const int32_t vu = bus.V_up[ui];
                    o_ug[j] = Fp::from_signed(g);
                    o_vu[j] = Fp::from_signed(vu);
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
                    const uint64_t xlo_v = xi & 0xFFFFU;
                    o_xlo[j] = Fp::from_raw_unchecked(xlo_v);
                    o_xhi[j] = Fp::from_raw_unchecked((xi >> 16) & 1U);
                    o_sn[j] = Fp::from_raw_unchecked(sn);
                    o_sp[j] = Fp::from_raw_unchecked(sp);
                    const uint64_t sd0_v = ds & 0xFFFFULL;
                    const uint64_t sd1_v = (ds >> 16) & 0xFFFFULL;
                    o_sd0[j] = Fp::from_raw_unchecked(sd0_v);
                    o_sd1[j] = Fp::from_raw_unchecked(sd1_v);
                    o_fi[j] = Fp::from_raw_unchecked(xi);
                    o_fv[j] = Fp::from_signed(luts.t_fn_out[T_FN_SILU_OFFSET + xi]);
                    ++loc_u16[xlo_v];
                    if (ds == 0ULL) z_u16 += 2ULL;
                    else { ++loc_u16[sd0_v]; ++loc_u16[sd1_v]; }
                    ++loc_silu[xi];

                    const int64_t prod = static_cast<int64_t>(bus.S_silu[ui]) * static_cast<int64_t>(vu);
                    Fp d2_fp;
                    sat_round_shift12_elem(prod, o_ylo[j], o_yhi[j], o_rp[j], o_ys[j], o_d0[j], o_d1[j], d2_fp);
                    if (d2_fp.v >= 256ULL) {
                        loc_err = 1;
                    } else {
                        ++loc_u8[d2_fp.v];
                    }
                    o_d2[j] = d2_fp;
                    ++loc_u16[o_ylo[j].v];
                    ++loc_u8[o_yhi[j].v];
                    ++loc_u12[o_rp[j].v];
                    if ((o_d0[j].v | o_d1[j].v) == 0ULL) z_u16 += 2ULL;
                    else { ++loc_u16[o_d0[j].v]; ++loc_u16[o_d1[j].v]; }
                }
                const size_t bytes = cnt * sizeof(Fp);
                std::memcpy(ug_fp + base, o_ug, bytes);
                std::memcpy(vu_fp + base, o_vu, bytes);
                std::memcpy(x_lo + base, o_xlo, bytes);
                std::memcpy(x_hi + base, o_xhi, bytes);
                std::memcpy(s_neg + base, o_sn, bytes);
                std::memcpy(s_pos + base, o_sp, bytes);
                std::memcpy(sd0 + base, o_sd0, bytes);
                std::memcpy(sd1 + base, o_sd1, bytes);
                std::memcpy(f_idx + base, o_fi, bytes);
                std::memcpy(f_val + base, o_fv, bytes);
                std::memcpy(y_lo + base, o_ylo, bytes);
                std::memcpy(y_hi + base, o_yhi, bytes);
                std::memcpy(r_p + base, o_rp, bytes);
                std::memcpy(y_s + base, o_ys, bytes);
                std::memcpy(d0 + base, o_d0, bytes);
                std::memcpy(d1 + base, o_d1, bytes);
                std::memcpy(d2 + base, o_d2, bytes);
            }
            if (loc_err != 0) swi_err.store(1, std::memory_order_relaxed);
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u12, loc_u12);
                merge_hist(hist_u8, loc_u8);
                merge_hist(hist_fn, loc_silu, T_FN_SILU_OFFSET);
            }
        }
        ARCHZKP_CHECK(swi_err.load(std::memory_order_relaxed) == 0);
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

        std::atomic<int> attn_err{0};
        constexpr size_t kBlk = 128ULL;
#if defined(_OPENMP)
#pragma omp parallel if (tier.B_attn >= 8U)
#endif
        {
            std::vector<uint64_t> loc_u16(T_U16_SIZE, 0ULL);
            std::vector<uint64_t> loc_u12(T_U12_SIZE, 0ULL);
            std::vector<uint64_t> loc_u8(256U, 0ULL);
            std::vector<uint64_t> loc_exp(T_FN_EXP18_SIZE, 0ULL);
            uint64_t z_u16 = 0ULL;
            int loc_err = 0;

            Fp b_qylo[kBlk], b_qyhi[kBlk], b_qr[kBlk], b_qs[kBlk], b_qd0[kBlk], b_qd1[kBlk];
            Fp b_oalo[kBlk], b_oahi[kBlk], b_ra0[kBlk], b_ra1[kBlk], b_ra2[kBlk];
            Fp b_rg0[kBlk], b_rg1[kBlk], b_rg2[kBlk];

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t h_i = 0; h_i < static_cast<int64_t>(tier.B_attn); ++h_i) {
                const uint32_t h = static_cast<uint32_t>(h_i);
                const int64_t qsc = static_cast<int64_t>(model.q_scale[h]);

                // 3D (B_attn, T, D)
                for (uint32_t t = 0; t < T; ++t) {
                    const uint64_t two_z = static_cast<uint64_t>(2LL * bus.Z_attn[static_cast<size_t>(h) * T + t]);
                    if (two_z < 1ULL) loc_err = 1;
                    const size_t row_base = (static_cast<size_t>(h) * T + t) * D;
                    for (uint32_t c0 = 0; c0 < D; c0 += static_cast<uint32_t>(kBlk)) {
                        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(kBlk), D - c0);
                        const size_t base = row_base + c0;
                        for (uint32_t j = 0; j < cnt; ++j) {
                            const size_t idx = base + j;
                            Fp d2_dum;
                            sat_round_shift12_elem(static_cast<int64_t>(bus.Q_attn[idx]) * qsc,
                                                   b_qylo[j], b_qyhi[j], b_qr[j], b_qs[j],
                                                   b_qd0[j], b_qd1[j], d2_dum);
                            if (!d2_dum.is_zero()) loc_err = 2;
                            ++loc_u16[b_qylo[j].v];
                            ++loc_u8[b_qyhi[j].v];
                            ++loc_u12[b_qr[j].v];
                            if ((b_qd0[j].v | b_qd1[j].v) == 0ULL) z_u16 += 2ULL;
                            else { ++loc_u16[b_qd0[j].v]; ++loc_u16[b_qd1[j].v]; }

                            const uint64_t o_u24 =
                                static_cast<uint64_t>(static_cast<int64_t>(bus.O_attn[idx]) + INT24_MAX + 1LL);
                            const uint64_t olo = o_u24 & 0xFFFFULL;
                            const uint64_t ohi = (o_u24 >> 16) & 0xFFULL;
                            b_oalo[j] = Fp::from_raw_unchecked(olo);
                            b_oahi[j] = Fp::from_raw_unchecked(ohi);
                            ++loc_u16[olo];
                            ++loc_u8[ohi];

                            const uint64_t rem = bus.rem_attn[idx];
                            if (rem >= two_z || (two_z >> 32) >= 256ULL) {
                                loc_err = 3;
                                continue;
                            }
                            const uint64_t rg = two_z - 1ULL - rem;
                            const uint64_t r0v = rem & 0xFFFFULL;
                            const uint64_t r1v = (rem >> 16) & 0xFFFFULL;
                            const uint64_t r2v = (rem >> 32) & 0xFFULL;
                            const uint64_t g0v = rg & 0xFFFFULL;
                            const uint64_t g1v = (rg >> 16) & 0xFFFFULL;
                            const uint64_t g2v = (rg >> 32) & 0xFFULL;
                            b_ra0[j] = Fp::from_raw_unchecked(r0v);
                            b_ra1[j] = Fp::from_raw_unchecked(r1v);
                            b_ra2[j] = Fp::from_raw_unchecked(r2v);
                            b_rg0[j] = Fp::from_raw_unchecked(g0v);
                            b_rg1[j] = Fp::from_raw_unchecked(g1v);
                            b_rg2[j] = Fp::from_raw_unchecked(g2v);
                            ++loc_u16[r0v]; ++loc_u16[r1v]; ++loc_u8[r2v];
                            ++loc_u16[g0v]; ++loc_u16[g1v]; ++loc_u8[g2v];
                        }
                        const size_t bytes = static_cast<size_t>(cnt) * sizeof(Fp);
                        std::memcpy(qh_ylo + base, b_qylo, bytes);
                        std::memcpy(qh_yhi + base, b_qyhi, bytes);
                        std::memcpy(qh_r + base, b_qr, bytes);
                        std::memcpy(qh_s + base, b_qs, bytes);
                        std::memcpy(qh_d0 + base, b_qd0, bytes);
                        std::memcpy(qh_d1 + base, b_qd1, bytes);
                        std::memcpy(oa_ylo + base, b_oalo, bytes);
                        std::memcpy(oa_yhi + base, b_oahi, bytes);
                        std::memcpy(ra0 + base, b_ra0, bytes);
                        std::memcpy(ra1 + base, b_ra1, bytes);
                        std::memcpy(ra2 + base, b_ra2, bytes);
                        std::memcpy(rg0 + base, b_rg0, bytes);
                        std::memcpy(rg1 + base, b_rg1, bytes);
                        std::memcpy(rg2 + base, b_rg2, bytes);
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
                        if (di >= (1U << 24) || do_ >= (1U << 24)) {
                            loc_err = 4;
                            continue;
                        }
                        const uint64_t di0 = di & 0xFFFFU;
                        const uint64_t di1 = (di >> 16) & 0xFFU;
                        const uint64_t do0 = do_ & 0xFFFFU;
                        const uint64_t do1 = (do_ >> 16) & 0xFFU;
                        din0[dst_ab] = Fp::from_raw_unchecked(di0);
                        din1[dst_ab] = Fp::from_raw_unchecked(di1);
                        dout0[dst_ab] = Fp::from_raw_unchecked(do0);
                        dout1[dst_ab] = Fp::from_raw_unchecked(do1);
                        ++loc_u16[di0]; ++loc_u8[di1];
                        ++loc_u16[do0]; ++loc_u8[do1];

                        const int64_t sqk_sh_i = bus.S_qk[src_ij] + static_cast<int64_t>(kShift47);
                        if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
                            loc_err = 5;
                            continue;
                        }
                        const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                        const uint64_t s0v = sqk_sh & 0xFFFFULL;
                        const uint64_t s1v = (sqk_sh >> 16) & 0xFFFFULL;
                        const uint64_t s2v = (sqk_sh >> 32) & 0xFFFFULL;
                        sqk0[dst_ab] = Fp::from_raw_unchecked(s0v);
                        sqk1[dst_ab] = Fp::from_raw_unchecked(s1v);
                        sqk2[dst_ab] = Fp::from_raw_unchecked(s2v);
                        ++loc_u16[s0v]; ++loc_u16[s1v]; ++loc_u16[s2v];

                        const int64_t rqk_v = bus.r_qk[src_ij];
                        if (rqk_v < 0LL || rqk_v >= 4096LL) {
                            loc_err = 6;
                            continue;
                        }
                        rqk_p[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
                        ++loc_u12[static_cast<size_t>(rqk_v)];

                        const uint32_t ui = bus.u_idx[src_ij];
                        if (ui >= T_FN_EXP18_SIZE) {
                            loc_err = 10;
                            continue;
                        }
                        uidx_p[dst_ab] = Fp::from_raw_unchecked(ui);
                        exp_idx[dst_ab] = Fp::from_raw_unchecked(T_FN_EXP18_OFFSET + ui);
                        exp_val[dst_ab] = Fp::from_raw_unchecked(bus.raw_exp[src_ij]);
                        ++loc_u16[ui];
                        ++loc_exp[ui];

                        const int64_t dbg_i = bus.d_big[src_ij];
                        if (dbg_i < 0LL || static_cast<uint64_t>(dbg_i) >= (1ULL << 48)) {
                            loc_err = 7;
                            continue;
                        }
                        const uint64_t dbg = static_cast<uint64_t>(dbg_i);
                        const uint64_t b0v = dbg & 0xFFFFULL;
                        const uint64_t b1v = (dbg >> 16) & 0xFFFFULL;
                        const uint64_t b2v = (dbg >> 32) & 0xFFFFULL;
                        db0[dst_ab] = Fp::from_raw_unchecked(b0v);
                        db1[dst_ab] = Fp::from_raw_unchecked(b1v);
                        db2[dst_ab] = Fp::from_raw_unchecked(b2v);
                        if (dbg == 0ULL) z_u16 += 3ULL;
                        else { ++loc_u16[b0v]; ++loc_u16[b1v]; ++loc_u16[b2v]; }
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
                    if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
                        loc_err = 8;
                        continue;
                    }
                    const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                    const uint64_t s0v = sqk_sh & 0xFFFFULL;
                    const uint64_t s1v = (sqk_sh >> 16) & 0xFFFFULL;
                    const uint64_t s2v = (sqk_sh >> 32) & 0xFFFFULL;
                    sqkd0[dst_d] = Fp::from_raw_unchecked(s0v);
                    sqkd1[dst_d] = Fp::from_raw_unchecked(s1v);
                    sqkd2[dst_d] = Fp::from_raw_unchecked(s2v);
                    ++loc_u16[s0v]; ++loc_u16[s1v]; ++loc_u16[s2v];

                    const int64_t rqk_v = bus.r_qk[src_ij];
                    if (rqk_v < 0LL || rqk_v >= 4096LL) {
                        loc_err = 11;
                        continue;
                    }
                    rqkd_p[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
                    ++loc_u12[static_cast<size_t>(rqk_v)];

                    const uint32_t ui = bus.u_idx[src_ij];
                    if (ui >= T_FN_EXP18_SIZE) {
                        loc_err = 10;
                        continue;
                    }
                    uidxd_p[dst_d] = Fp::from_raw_unchecked(ui);
                    expd_idx[dst_d] = Fp::from_raw_unchecked(T_FN_EXP18_OFFSET + ui);
                    expd_val[dst_d] = Fp::from_raw_unchecked(bus.raw_exp[src_ij]);
                    ++loc_u16[ui];
                    ++loc_exp[ui];

                    const int64_t dbg_i = bus.d_big[src_ij];
                    if (dbg_i < 0LL || static_cast<uint64_t>(dbg_i) >= (1ULL << 48)) {
                        loc_err = 12;
                        continue;
                    }
                    const uint64_t dbg = static_cast<uint64_t>(dbg_i);
                    const uint64_t b0v = dbg & 0xFFFFULL;
                    const uint64_t b1v = (dbg >> 16) & 0xFFFFULL;
                    const uint64_t b2v = (dbg >> 32) & 0xFFFFULL;
                    dbd0[dst_d] = Fp::from_raw_unchecked(b0v);
                    dbd1[dst_d] = Fp::from_raw_unchecked(b1v);
                    dbd2[dst_d] = Fp::from_raw_unchecked(b2v);
                    if (dbg == 0ULL) z_u16 += 3ULL;
                    else { ++loc_u16[b0v]; ++loc_u16[b1v]; ++loc_u16[b2v]; }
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
                        if (t < jp + b_t_hi) {
                            loc_err = 9;
                            continue;
                        }
                        const uint32_t dpk = t - jp - b_t_hi;
                        tables[T1_ATTN_APK][ht] = Fp::from_raw_unchecked(apk);
                        tables[T1_ATTN_BPK][ht] = Fp::from_raw_unchecked(bpk);
                        const uint64_t d0v = dpk & 0xFFFFU;
                        const uint64_t d1v = (dpk >> 16) & 0xFFU;
                        dpk0[ht] = Fp::from_raw_unchecked(d0v);
                        dpk1[ht] = Fp::from_raw_unchecked(d1v);
                        ++loc_u16[d0v];
                        ++loc_u8[d1v];
                        const size_t dst_ab = (static_cast<size_t>(h) * Th + apk) * T + bpk;
                        tables[T1_M_ATTN_PEAK][dst_ab] += Fp::one();
                    } else {
                        tables[T1_ATTN_APK][ht] = Fp::zero();
                        tables[T1_ATTN_BPK][ht] = Fp::zero();
                        dpk0[ht] = Fp::zero();
                        dpk1[ht] = Fp::zero();
                        ++z_u16;
                        ++loc_u8[0];
                    }
                }
            }
            if (loc_err != 0) attn_err.store(loc_err, std::memory_order_relaxed);
            loc_u16[0] += z_u16;
#if defined(_OPENMP)
#pragma omp critical
#endif
            {
                merge_hist(hist_u16, loc_u16);
                merge_hist(hist_u12, loc_u12);
                merge_hist(hist_u8, loc_u8);
                merge_hist(hist_fn, loc_exp, T_FN_EXP18_OFFSET);
            }
        }
        ARCHZKP_CHECK(attn_err.load(std::memory_order_relaxed) == 0);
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

    // Verify exact fused histogram totals against packed chunk capacities and commit multiplicity tables!
    auto write_and_verify_hist = [&](const FlatPackPlan& fp_plan, const std::vector<uint64_t>& counts, uint32_t mult_tid) {
        uint64_t expected_total = 0ULL;
        for (uint64_t len : fp_plan.chunk_lens) expected_total += len;
        uint64_t got_total = 0ULL;
        for (size_t b = 0; b < counts.size(); ++b) {
            got_total += counts[b];
            tables[mult_tid][b] = Fp(counts[b]);
        }
        ARCHZKP_CHECK(got_total == expected_total);
    };
    write_and_verify_hist(plan.u16_plan, hist_u16, T1_M_U16);
    write_and_verify_hist(plan.u12_plan, hist_u12, T1_M_U12);
    write_and_verify_hist(plan.u8_plan, hist_u8, T1_M_U8);
    write_and_verify_hist(plan.fn_plan, hist_fn, T1_M_FN);

    tables.clear();
    out.tree1 = JointMasterTree::commit_fp_owned(plan.tree1_layout, online_prf_seed, std::move(packed), prefer_cuda);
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

    static_assert(sizeof(ExtField) == 24ULL &&
                      ExtField::zero().c0.v == 0ULL &&
                      ExtField::zero().c1.v == 0ULL &&
                      ExtField::zero().c2.v == 0ULL,
                  "ExtField zero representation");

    // Pack large Tree 2 tables (W_STAR_EMB, U_BAR, W_BAR) directly into ONE HugePageBuffer<ExtField>
    // for zero-copy move-in via JointMasterTree::commit_ext_owned!
    const size_t t2_k_data = static_cast<size_t>(plan.tree2_layout.k_data);
    HugePageBuffer<ExtField> packed2(static_cast<size_t>(plan.tree2_layout.m_rows) * t2_k_data);
    auto t2_slot = [&](uint32_t tid) -> std::span<ExtField> {
        const auto& e = plan.tree2_layout.tables[tid];
        const size_t off = static_cast<size_t>(e.row_start) * t2_k_data + static_cast<size_t>(e.col_start);
        return std::span<ExtField>(packed2.data() + off, static_cast<size_t>(e.num_elems));
    };

    std::vector<std::vector<ExtField>> t2(NUM_TREE2_TABLES);
    const auto t2_w_star_emb = t2_slot(T2_W_STAR_EMB);
    const auto t2_u_bar = t2_slot(T2_U_BAR);
    const auto t2_w_bar = t2_slot(T2_W_BAR);
    ZeroInitBuf<ExtField> w_bar_tmp(static_cast<size_t>(tier.R_cap) * D);
    ZeroInitBuf<ExtField> x_bar_tmp(static_cast<size_t>(tier.S_cap) * D);

#if defined(ARCHZKP_CUDA_ENABLED)
    const bool use_cuda = prefer_cuda && is_cuda_available() &&
                          cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL;
    cuda::GpuLinBarCache lin_bar_cache;
    const JointMasterTree& static_tree = pcs.tree(0U);
    const JointMasterTree& tree1 = pcs.tree(1U);
    const Fp* t1_dev_fp = tree1.device_data_fp();
    const auto& t1_lay = tree1.layout();
    const size_t t1_dev_len = static_cast<size_t>(t1_lay.m_rows) * static_cast<size_t>(t1_lay.k_data);
    auto t1_dev_ptr = [&](uint32_t tid, size_t expected_elems) -> const Fp* {
        if (!use_cuda || t1_dev_fp == nullptr || tid >= t1_lay.tables.size()) return nullptr;
        const auto& ent = t1_lay.tables[tid];
        if (ent.num_elems != expected_elems) return nullptr;
        if (ent.num_elems > t1_lay.k_data && ent.col_start != 0ULL) return nullptr;
        const uint64_t col_base = (ent.num_elems <= t1_lay.k_data) ? ent.col_start : 0ULL;
        const size_t off = static_cast<size_t>(ent.row_start) * static_cast<size_t>(t1_lay.k_data) +
                           static_cast<size_t>(col_base);
        if (off + expected_elems > t1_dev_len) return nullptr;
        return t1_dev_fp + off;
    };
#else
    const bool use_cuda = false;
#endif

    // Single-pass dual 1-axis fold of ST_W (zero-H2D from HBM-resident Tree 0 when available!)
    // -> BOTH T2_W_STAR_EMB (eq_emb_c) AND w_bar_tmp (eq_mm_c)!
    if (use_cuda && static_cast<uint64_t>(tier.R_cap) * D >= 4096ULL) {
#if defined(ARCHZKP_CUDA_ENABLED)
        bool did_gpu_w = false;
        const auto& st_lay = static_tree.layout();
        if (static_tree.device_data_fp() != nullptr && ST_W < st_lay.tables.size()) {
            const auto& ew = st_lay.tables[ST_W];
            const size_t w_need = static_cast<size_t>(tier.R_cap) * D * D;
            const uint64_t col_base = (ew.num_elems <= st_lay.k_data) ? ew.col_start : 0ULL;
            const size_t w_off = static_cast<size_t>(ew.row_start) * static_cast<size_t>(st_lay.k_data) +
                                 static_cast<size_t>(col_base);
            if (ew.num_elems == w_need && (ew.col_start == 0ULL || ew.num_rows == 1ULL) &&
                w_off + w_need <= static_cast<size_t>(st_lay.m_rows) * static_cast<size_t>(st_lay.k_data)) {
                cuda::cuda_auth_fold_w_dev_fp_dual_1axis(
                    static_tree.device_data_fp() + w_off, tier.R_cap, D, eq_emb_c, eq_mm_c,
                    t2_w_star_emb, w_bar_tmp.span(), &lin_bar_cache);
                did_gpu_w = true;
            }
        }
        if (!did_gpu_w) {
            cuda::cuda_auth_fold_w_packed_dual_1axis(
                model.W_packed, tier.R_cap, D, eq_emb_c, eq_mm_c,
                t2_w_star_emb, w_bar_tmp.span(), &lin_bar_cache);
        }
#endif
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.R_cap >= 64U)
#endif
        for (int64_t r = 0; r < static_cast<int64_t>(tier.R_cap); ++r) {
            const uint8_t* w_r = model.W_packed.data() + static_cast<size_t>(r) * D * D * 3ULL;
            ExtField* out_emb = t2_w_star_emb.data() + static_cast<size_t>(r) * D;
            ExtField* out_mm = w_bar_tmp.data() + static_cast<size_t>(r) * D;
            for (uint32_t k = 0; k < D; ++k) {
                const uint8_t* w_rk = w_r + static_cast<size_t>(k) * D * 3ULL;
                ExtField acc_e = ExtField::zero();
                ExtField acc_m = ExtField::zero();
                for (uint32_t c = 0; c < D; ++c) {
                    const int32_t wv = unpack_i24_3bytes(w_rk + static_cast<size_t>(c) * 3ULL);
                    if (wv != 0) {
                        const Fp wf = Fp::from_signed(wv);
                        acc_e += eq_emb_c[c] * wf;
                        acc_m += eq_mm_c[c] * wf;
                    }
                }
                out_emb[k] = acc_e;
                out_mm[k] = acc_m;
            }
        }
    }

    // Helper: zero-H2D 2-axis fold directly over HBM-resident Tree-1 Fp slice when available.
    auto fold_t1_bc_i32 = [&](uint32_t tid, std::span<const int32_t> host_src,
                              uint32_t A, uint32_t B, uint32_t C,
                              std::span<const ExtField> eq_b, std::span<const ExtField> eq_c) -> std::vector<ExtField> {
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t n_tot = static_cast<size_t>(A) * B * C;
        if (n_tot >= 16384ULL) {
            if (const Fp* d_p = t1_dev_ptr(tid, n_tot); d_p != nullptr) {
                std::vector<ExtField> out_v(A, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_bc(d_p, A, B, C, eq_b, eq_c, out_v);
                return out_v;
            }
        }
#else
        (void)tid;
#endif
        return fold_i32_bc(host_src, A, B, C, eq_b, eq_c, prefer_cuda);
    };
    auto fold_t1_bc_i64 = [&](uint32_t tid, std::span<const int64_t> host_src,
                              uint32_t A, uint32_t B, uint32_t C,
                              std::span<const ExtField> eq_b, std::span<const ExtField> eq_c) -> std::vector<ExtField> {
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t n_tot = static_cast<size_t>(A) * B * C;
        if (n_tot >= 16384ULL) {
            if (const Fp* d_p = t1_dev_ptr(tid, n_tot); d_p != nullptr) {
                std::vector<ExtField> out_v(A, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_bc(d_p, A, B, C, eq_b, eq_c, out_v);
                return out_v;
            }
        }
#else
        (void)tid;
#endif
        return fold_i64_bc(host_src, A, B, C, eq_b, eq_c, prefer_cuda);
    };

    t2[T2_Y_STAR_EMB] = fold_i32_c(bus.Y_emb, tier.B_emb_max, T, D, eq_emb_c, prefer_cuda);
    t2[T2_Z_LOGIT_K_FOLD] = fold_t1_bc_i32(T1_Z_LOGIT_K, z_logit_k_i32, K_pad, tok.B_V, D, eq_bv, eq_lc);

    // X_logit_t_fold[t] = sum_{b_v, c} eq(alpha_bv, b_v)*eq(alpha_lc, c)*X[S_cap - B_V + b_v, t, c]
    t2[T2_X_LOGIT_T_FOLD].assign(T, ExtField::zero());
    {
        const uint32_t s_base = tier.S_cap - tok.B_V;
        const size_t x_sub_off = static_cast<size_t>(s_base) * T * D;
        const size_t x_sub_len = static_cast<size_t>(tok.B_V) * T * D;
        bool did_gpu_xlog = false;
        if (use_cuda && x_sub_len >= 16384ULL) {
#if defined(ARCHZKP_CUDA_ENABLED)
            if (const Fp* d_x_all = t1_dev_ptr(T1_X, bus.X.size()); d_x_all != nullptr) {
                did_gpu_xlog = cuda::cuda_auth_fold_x_logit_t_dev_fp(
                    d_x_all + x_sub_off, tok.B_V, T, D, eq_bv, eq_lc, t2[T2_X_LOGIT_T_FOLD]);
            }
            if (!did_gpu_xlog) {
                did_gpu_xlog = cuda::cuda_auth_fold_x_logit_t(
                    std::span<const int32_t>(bus.X.data() + x_sub_off, x_sub_len),
                    tok.B_V, T, D, eq_bv, eq_lc, t2[T2_X_LOGIT_T_FOLD]);
            }
#endif
        }
        if (!did_gpu_xlog) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (T >= 4U)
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
    }

    // Step 2 LinearPool Round-1 tables
    t2[T2_A_ACC] = fold_t1_bc_i64(T1_ACC_LIN, bus.Acc_lin, tier.N_lin, T, D, eq_mm_t, eq_mm_c);
    if (use_cuda && bus.X.size() >= 16384ULL) {
#if defined(ARCHZKP_CUDA_ENABLED)
        if (const Fp* d_x = t1_dev_ptr(T1_X, bus.X.size()); d_x != nullptr) {
            cuda::cuda_auth_fold_x_bar_dev_fp_b(d_x, tier.S_cap, T, D, eq_mm_t, x_bar_tmp.span(), &lin_bar_cache);
        } else {
            cuda::cuda_auth_fold_x_bar_b(bus.X, tier.S_cap, T, D, eq_mm_t, x_bar_tmp.span(), &lin_bar_cache);
        }
#endif
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.S_cap >= 32U)
#endif
        for (int64_t a = 0; a < static_cast<int64_t>(tier.S_cap); ++a) {
            const int32_t* p_a = bus.X.data() + static_cast<size_t>(a) * T * D;
            ExtField* out_a = x_bar_tmp.data() + static_cast<size_t>(a) * D;
            for (uint32_t b = 0; b < T; ++b) {
                const ExtField wb = eq_mm_t[b];
                const int32_t* p_ab = p_a + static_cast<size_t>(b) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    const int32_t v = p_ab[c];
                    if (v != 0) out_a[c] += wb * Fp::from_signed(v);
                }
            }
        }
    }

    // Gather T2_U_BAR & T2_W_BAR in parallel (THP-backed ZeroInitBuf avoids single-threaded resize zeroing!)
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
        const size_t ui = static_cast<size_t>(i);
        std::memcpy(t2_u_bar.data() + ui * D,
                    x_bar_tmp.data() + static_cast<size_t>(model.src_X[ui]) * D,
                    static_cast<size_t>(D) * sizeof(ExtField));
        std::memcpy(t2_w_bar.data() + ui * D,
                    w_bar_tmp.data() + static_cast<size_t>(model.wid[ui]) * D,
                    static_cast<size_t>(D) * sizeof(ExtField));
    }

    t2[T2_P_MM].resize(tier.I_mm);
    t2[T2_G_SLOT].resize(tier.I_mm);
    bool did_gpu_pmm = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (use_cuda && tier.I_mm >= 256U && lin_bar_cache.has_x_bar() && lin_bar_cache.has_w_bar()) {
        did_gpu_pmm = cuda::cuda_compute_lin_p_mm_from_cache(
            lin_bar_cache, tier.I_mm, D, model.src_X, model.wid, t2[T2_P_MM]);
    }
#endif
    if (did_gpu_pmm) {
        for (uint32_t i = 0; i < tier.I_mm; ++i) {
            t2[T2_G_SLOT][i] = eq_rho_u[model.acc_slot[i]];
        }
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
            const size_t ui = static_cast<size_t>(i);
            const ExtField* ub = t2_u_bar.data() + ui * D;
            const ExtField* wb = t2_w_bar.data() + ui * D;
            ExtField dot = ExtField::zero();
            for (uint32_t k = 0; k < D; ++k) dot += ub[k] * wb[k];
            t2[T2_P_MM][ui] = dot;
            t2[T2_G_SLOT][ui] = eq_rho_u[model.acc_slot[ui]];
        }
    }

    // Release host x_bar_tmp / w_bar_tmp immediately whenever GPU cache already retains them (-426 MiB host RSS!)
#if defined(ARCHZKP_CUDA_ENABLED)
    if (lin_bar_cache.has_x_bar()) x_bar_tmp.release();
    if (lin_bar_cache.has_w_bar()) w_bar_tmp.release();
#endif

    // Step 3 RMSNorm Round-1 tables
    t2[T2_SP_BAR] = fold_u64_b(bus.sigma_part, tier.B_norm, T, eq_norm_t);
    t2[T2_SIG_BAR] = fold_u64_b(bus.Sigma_grp, tier.G_norm, T, eq_norm_t);
    t2[T2_G_GRP].resize(tier.B_norm);
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        t2[T2_G_GRP][u] = eq_rho_g[model.grp_id[u]];
    }

    // Step 4 Attention Round-1 tables
    t2[T2_A_STAR_ATTN] = fold_i64_c(bus.Acc_attn, tier.B_attn, T, D, eq_av_c, prefer_cuda);
    t2[T2_V_STAR_ATTN] = fold_i32_c(bus.V_attn, tier.B_attn, T, D, eq_av_c, prefer_cuda);

    // Step 5 BusWiring 1D fingerprints (zero-H2D from HBM-resident Tree 1 where available!)
    t2[T2_D_BUS] = fold_t1_bc_i32(T1_X, bus.X, tier.S_cap, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_RES_LIN] = fold_t1_bc_i32(T1_RES_LIN, bus.Res_lin, tier.N_lin, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_U_NORM] = fold_t1_bc_i32(T1_U_NORM, bus.U_norm, tier.B_norm, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_U_ROPE] = fold_t1_bc_i32(T1_U_ROPE, bus.U_rope, tier.B_rope, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_U_GATE] = fold_t1_bc_i32(T1_U_GATE, bus.U_gate, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_V_UP] = fold_t1_bc_i32(T1_V_UP, bus.V_up, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_Q_ATTN] = fold_t1_bc_i32(T1_Q_ATTN, bus.Q_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_K_ATTN] = fold_t1_bc_i32(T1_K_ATTN, bus.K_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_RD_V_ATTN] = fold_t1_bc_i32(T1_V_ATTN, bus.V_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c);

    t2[T2_WR_Y_EMB] = fold_t1_bc_i32(T1_Y_EMB, bus.Y_emb, tier.B_emb_max, T, D, eq_zeta_t, eq_zeta_c);
    t2[T2_WR_Y_LIN] = fold_i32_bc(bus.Y_lin, tier.N_lin, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_NORM] = fold_i32_bc(bus.Y_norm, tier.B_norm, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_ROPE] = fold_i32_bc(bus.Y_rope, tier.B_rope, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_Y_SWIGLU] = fold_i32_bc(bus.Y_swiglu, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);
    t2[T2_WR_O_ATTN] = fold_i32_bc(bus.O_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda);

    Tree2And3BuildOutput out;
    {
        for (uint32_t i = 0; i < NUM_TREE2_TABLES; ++i) {
            if (i == T2_W_STAR_EMB || i == T2_U_BAR || i == T2_W_BAR) continue;
            auto dst = t2_slot(i);
            ARCHZKP_CHECK(t2[i].size() == dst.size());
            if (!t2[i].empty()) {
                std::memcpy(dst.data(), t2[i].data(), t2[i].size() * sizeof(ExtField));
            }
            release_vec(t2[i]);
        }
        release_vec(t2);
        out.tree2 = JointMasterTree::commit_ext_owned(plan.tree2_layout, seed2, std::move(packed2), prefer_cuda);
    }

    // Register & absorb Tree 2 BEFORE squeezing Round-2 challenges (tau_i, alpha_mm_k)!
    const uint32_t tid2 = pcs.register_tree(&out.tree2, &tr);
    ARCHZKP_CHECK(tid2 == 2U);
    ch.squeeze_round2(tier, tr);

    // Build tiny 1D Tree 3 via exact algebraic contraction from cached x_bar_tmp / w_bar_tmp:
    //   T3_X_TILDE[s]  == sum_k eq_mm_k[k] * x_bar_tmp[s, k]
    //   T3_WB_TILDE[r] == sum_k eq_mm_k[k] * w_bar_tmp[r, k]
    //   T3_U_TILDE[i]  == T3_X_TILDE[src_X[i]]
    //   T3_W_TILDE[i]  == T3_WB_TILDE[wid[i]]
    const auto eq_mm_k = build_eq_table_local(ch.alpha_mm_k);
    std::vector<std::vector<ExtField>> t3(NUM_TREE3_TABLES);
    t3[T3_X_TILDE].resize(tier.S_cap);
    t3[T3_WB_TILDE].resize(tier.R_cap);

    bool did_gpu_x_tilde = false;
    bool did_gpu_wb_tilde = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (use_cuda && lin_bar_cache.has_x_bar()) {
        did_gpu_x_tilde = cuda::cuda_fold_x_tilde_from_cache(
            lin_bar_cache, tier.S_cap, D, eq_mm_k, t3[T3_X_TILDE]);
    }
    if (use_cuda && lin_bar_cache.has_w_bar()) {
        did_gpu_wb_tilde = cuda::cuda_fold_wb_tilde_from_cache(
            lin_bar_cache, tier.R_cap, D, eq_mm_k, t3[T3_WB_TILDE]);
    }
    lin_bar_cache.release();
#endif
    if (!did_gpu_x_tilde) {
        if (!x_bar_tmp.empty()) {
            t3[T3_X_TILDE] = fold_ext_b(x_bar_tmp.span(), tier.S_cap, D, eq_mm_k, prefer_cuda);
        } else {
            t3[T3_X_TILDE] = fold_i32_bc(bus.X, tier.S_cap, T, D, eq_mm_t, eq_mm_k, prefer_cuda);
        }
    }
    x_bar_tmp.release();

    if (!did_gpu_wb_tilde) {
        if (!w_bar_tmp.empty()) {
            t3[T3_WB_TILDE] = fold_ext_b(w_bar_tmp.span(), tier.R_cap, D, eq_mm_k, prefer_cuda);
        } else {
            t3[T3_WB_TILDE] = fold_w_packed_2axis(model, ch.alpha_mm_k, ch.alpha_mm_c, prefer_cuda);
        }
    }
    w_bar_tmp.release();

    t3[T3_U_TILDE].resize(tier.I_mm);
    t3[T3_W_TILDE].resize(tier.I_mm);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 4096U)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
        const size_t ui = static_cast<size_t>(i);
        t3[T3_U_TILDE][ui] = t3[T3_X_TILDE][model.src_X[ui]];
        t3[T3_W_TILDE][ui] = t3[T3_WB_TILDE][model.wid[ui]];
    }

    {
        std::vector<std::span<const ExtField>> t3_spans(NUM_TREE3_TABLES);
        for (uint32_t i = 0; i < NUM_TREE3_TABLES; ++i) t3_spans[i] = t3[i];
        out.tree3 = JointMasterTree::commit_ext(plan.tree3_layout, seed3, t3_spans, prefer_cuda);
    }
    for (auto& tbl : t3) release_vec(tbl);
    release_vec(t3);
    trim_host_heap();

    const uint32_t tid3 = pcs.register_tree(&out.tree3, &tr);
    ARCHZKP_CHECK(tid3 == 3U);
    return out;
}

// ============================================================================
// 8. Exact O(B_attn * T * D) Prefix/Suffix Contraction Prover for ZC[18]
// ============================================================================

inline ExtField squeeze_ext_nonzero_local(Transcript& tr, std::string_view label) {
    for (uint64_t attempt = 0;; ++attempt) {
        std::string lbl(label);
        if (attempt > 0ULL) {
            lbl += "#";
            lbl += std::to_string(attempt);
        }
        const ExtField e = tr.squeeze_ext(lbl);
        if (!e.is_zero()) {
            return e;
        }
    }
}

// Wire-, transcript-, and claim-identical O(B_attn * T * D) prover for ZC[18] (s4/attn_qk_tri),
// exploiting LSB-first axis order {B_attn, T/2, T, D} (c -> b -> a -> h) and the block-triangular
// recurrence of I_le(a, b) = 1[b <= a]. Verified directly by unmodified verify_gruen_zerocheck!
std::pair<ZeroCheckProof, ZeroCheckOutput> prove_attn_qk_tri_contracted(
    const TierConfig& tier,
    uint32_t T,
    std::span<const ExtField> tau_qk,
    std::span<const PcsColRef> priv_cols,
    std::span<const PublicCol> pub_cols,
    const PointwisePolyCallback& poly,
    const LinearForm& start_f,
    const BatchWitnessBus& bus,
    ProverPcsSession& pcs,
    Transcript& tr) {
    const uint32_t H = tier.B_attn;
    const uint32_t Th = T / 2U;
    const uint32_t D = tier.D;
    const uint32_t l_D = log2_exact_u64(D);
    const uint32_t l_T = log2_exact_u64(T);
    const uint32_t l_Th = log2_exact_u64(Th);
    const uint32_t l_H = log2_exact_u64(H);
    const uint32_t ell = l_D + l_T + l_Th + l_H;
    constexpr uint32_t d = 3U;
    constexpr uint32_t d_y = 3U;
    constexpr uint32_t n_priv = 5U;

    ARCHZKP_CHECK(priv_cols.size() == n_priv && pub_cols.size() == 1U);
    ARCHZKP_CHECK(tau_qk.size() == l_H + l_Th + l_T);

    // 1. Identical statement & root transcript absorption as prove_gruen_zerocheck
    const std::string sid("s4/attn_qk_tri");
    tr.absorb_bytes("zc/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("zc/mode", static_cast<uint64_t>(ZeroCheckMode::SUM));
    tr.absorb_u64("zc/ell", ell);
    tr.absorb_u64("zc/deg", d);
    tr.absorb_u64("zc/pdeg", d_y);
    tr.absorb_u64("zc/npriv", priv_cols.size());
    for (size_t i = 0; i < priv_cols.size(); ++i) priv_cols[i].absorb_into(tr, "zc/p" + std::to_string(i));
    tr.absorb_u64("zc/npub", pub_cols.size());
    for (size_t i = 0; i < pub_cols.size(); ++i) pub_cols[i].absorb_into(tr, "zc/b" + std::to_string(i));

    {
        std::vector<uint32_t> tids;
        for (const auto& c : priv_cols) {
            if (!c.is_virtual) tids.push_back(c.tree_idx);
        }
        for (const auto& tm : start_f.table_terms) tids.push_back(tm.tree_idx);
        for (const auto& bm : start_f.bilinear_terms) tids.push_back(bm.tree_idx);
        if (pcs.has_mask_tree()) tids.push_back(pcs.mask_tree_idx());
        std::sort(tids.begin(), tids.end());
        tids.erase(std::unique(tids.begin(), tids.end()), tids.end());
        tr.absorb_u64("zc/comm/nroots", tids.size());
        for (size_t i = 0; i < tids.size(); ++i) {
            tr.absorb_u64("zc/comm/rt_id_" + std::to_string(i), tids[i]);
            tr.absorb_digest("zc/comm/rt_" + std::to_string(i), pcs.tree(tids[i]).root());
        }
        tr.absorb_u64("zc/has_start", 1ULL);
        absorb_linear_form(tr, "zc/start", start_f);
    }

    // 2. Identical mask slot allocation & hiding polynomial U(X_0..X_{ell-1}, Y)
    const size_t u_slots_cnt = static_cast<size_t>(ell) * d + d_y + 1ULL;
    const uint32_t u_slot_base = pcs.alloc_mask_slots(u_slots_cnt);
    const uint32_t end_slot_base = pcs.alloc_mask_slots(n_priv);

    std::vector<ExtField> m(u_slots_cnt);
    for (size_t i = 0; i < u_slots_cnt; ++i) {
        m[i] = pcs.get_mask_value(u_slot_base + static_cast<uint32_t>(i));
    }
    auto u_spatial = [&](uint32_t r, uint32_t k) noexcept -> ExtField {
        return (k == 0U) ? ExtField::zero() : m[static_cast<size_t>(r) * d + (k - 1U)];
    };
    auto u_y = [&](uint32_t k) noexcept -> ExtField {
        return m[static_cast<size_t>(ell) * d + k];
    };
    auto sum_u_spatial_01 = [&](uint32_t r) noexcept -> ExtField {
        return u_spatial(r, 1U) + u_spatial(r, 2U) + u_spatial(r, 3U);
    };
    auto eval_u_spatial_at = [&](uint32_t r, ExtField x) noexcept -> ExtField {
        const ExtField x2 = x * x;
        const ExtField x3 = x2 * x;
        return u_spatial(r, 1U) * x + u_spatial(r, 2U) * x2 + u_spatial(r, 3U) * x3;
    };

    const ExtField pub_c = start_f.public_part();
    ExtField diff_pub_minus_c = ExtField::zero();
    for (const auto& [slot, coeff] : start_f.mask_terms) {
        diff_pub_minus_c -= coeff * pcs.get_mask_value(slot);
    }
    for (const auto& tm : start_f.table_terms) {
        const auto& tr_obj = pcs.tree(tm.tree_idx);
        ExtField val = ExtField::zero();
        if (!tr_obj.layout().is_ext) {
            size_t rem_bits = tm.point.size();
            uint64_t slice_off = 0ULL;
            while (rem_bits > 0U) {
                const ExtField& bit_v = tm.point[rem_bits - 1U];
                if (bit_v.is_zero()) {
                    --rem_bits;
                } else if (bit_v == ExtField::one()) {
                    --rem_bits;
                    slice_off += (1ULL << rem_bits);
                } else {
                    break;
                }
            }
            const uint64_t sub_len = 1ULL << rem_bits;
            const Fp* ptr = t1_slice_ptr_fp(tr_obj, tm.table_id, slice_off, sub_len);
            if (rem_bits == 0U) {
                val = ExtField(ptr[0]);
            } else {
                // O(sqrt(L))-memory split-eq evaluation (eliminates 2 x 2^21 full eq_table builds!)
                const size_t m_lo = rem_bits / 2U;
                const size_t m_hi = rem_bits - m_lo;
                const auto eq_lo = build_eq_table_local(std::span<const ExtField>(tm.point.data(), m_lo));
                const auto eq_hi = build_eq_table_local(std::span<const ExtField>(tm.point.data() + m_lo, m_hi));
                const size_t n_lo = eq_lo.size();
                const size_t n_hi = eq_hi.size();
                std::vector<ExtField> hi_parts(n_hi, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sub_len >= 16384ULL && n_hi >= 4)
#endif
                for (int64_t hi_i = 0; hi_i < static_cast<int64_t>(n_hi); ++hi_i) {
                    const size_t hi = static_cast<size_t>(hi_i);
                    const Fp* row = ptr + hi * n_lo;
                    ExtField inner = ExtField::zero();
                    for (size_t lo = 0; lo < n_lo; ++lo) {
                        const Fp v = row[lo];
                        if (v.v != 0ULL) inner += eq_lo[lo] * v;
                    }
                    hi_parts[hi] = eq_hi[hi] * inner;
                }
                for (size_t hi = 0; hi < n_hi; ++hi) val += hi_parts[hi];
            }
        } else {
            val = tr_obj.eval_table_mle(tm.table_id, tm.point);
        }
        diff_pub_minus_c -= tm.coeff * val;
    }

    ZeroCheckProof prf;
    prf.mode = ZeroCheckMode::SUM;
    prf.num_vars = ell;
    prf.degree = d;
    prf.priv_degree = d_y;
    prf.num_end_values = n_priv;
    {
        ExtField hs = ExtField::zero();
        Fp pow2 = Fp::one();
        const Fp two = Fp::from_raw_unchecked(2ULL);
        for (uint32_t r = 0; r < ell; ++r) {
            hs += sum_u_spatial_01(r) * pow2;
            pow2 *= two;
        }
        hs += u_y(0U) * pow2;
        prf.hs = hs;
    }
    prf.round_scalars.resize(static_cast<size_t>(ell) * d);

    tr.absorb_ext("zc/hs", prf.hs);
    const ExtField eps = squeeze_ext_nonzero_local(tr, "zc/eps");
    ExtField cur = prf.hs + eps * pub_c;

    std::vector<ExtField> gammas(ell);
    ExtField prefix_u = ExtField::zero();
    ExtField prod_gamma = ExtField::one();

    auto commit_plain_round = [&](uint32_t r, const std::array<ExtField, 4>& f_ev) -> ExtField {
        ExtField future_sum = ExtField::zero();
        Fp pow2 = Fp::one();
        const Fp two = Fp::from_raw_unchecked(2ULL);
        for (uint32_t m_idx = r + 1U; m_idx < ell; ++m_idx) {
            future_sum += sum_u_spatial_01(m_idx) * pow2;
            pow2 *= two;
        }
        future_sum += u_y(0U) * pow2;

        const ExtField shift_k = eps * diff_pub_minus_c * prod_gamma;
        std::array<ExtField, 4> h_ev{};
        for (uint32_t k = 0U; k <= d; ++k) {
            const Fp xf = Fp::from_raw_unchecked(k);
            const ExtField ux = eval_u_spatial_at(r, ExtField(xf));
            const ExtField u_k = prefix_u * xf + ux + future_sum;
            h_ev[k] = u_k + eps * f_ev[k] + shift_k * xf;
        }
        ARCHZKP_CHECK(h_ev[0] + h_ev[1] == cur);

        prf.round_scalars[static_cast<size_t>(r) * d + 0U] = h_ev[0];
        tr.absorb_ext("zc/r" + std::to_string(r) + "_h0", h_ev[0]);
        prf.round_scalars[static_cast<size_t>(r) * d + 1U] = h_ev[2];
        tr.absorb_ext("zc/r" + std::to_string(r) + "_h2", h_ev[2]);
        prf.round_scalars[static_cast<size_t>(r) * d + 2U] = h_ev[3];
        tr.absorb_ext("zc/r" + std::to_string(r) + "_h3", h_ev[3]);

        const ExtField gamma_r = tr.squeeze_ext("zc/g" + std::to_string(r));
        gammas[r] = gamma_r;
        cur = eval_univariate_from_evals(std::span<const ExtField>(h_ev.data(), d + 1U), gamma_r);
        prefix_u = prefix_u * gamma_r + eval_u_spatial_at(r, gamma_r);
        prod_gamma *= gamma_r;
        return gamma_r;
    };

    // Factor eq(tau_qk, (h, a, b)) = eq_h[h] * eq_a[a] * eq_b[b]
    const auto tau_ax = split_axis_points(tau_qk, std::array<uint32_t, 3>{H, Th, T});
    std::vector<ExtField> eq_h = build_eq_table_local(tau_ax[0]);
    std::vector<ExtField> eq_a = build_eq_table_local(tau_ax[1]);
    std::vector<ExtField> eq_b = build_eq_table_local(tau_ax[2]);

    const ExtField ext_one = ExtField::one();
    const Fp fp_3 = Fp::from_raw_unchecked(3ULL);

    // ------------------------------------------------------------------------
    // Phase 1: c-rounds (r = 0 .. l_D - 1), O(H * T * cur_D) via prefix/suffix scans
    // ------------------------------------------------------------------------
    std::vector<ExtField> Qlo, Qhi, K_cur, Krev;
    bool did_gpu_phase1 = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (pcs.prefer_cuda() && is_cuda_available() && static_cast<size_t>(H) * T * D >= 65536ULL) {
        did_gpu_phase1 = cuda::cuda_attn_qk_tri_phase1(
            H, T, D, bus.Q_hat, bus.K_attn, eq_h, eq_a, eq_b, commit_plain_round,
            Qlo, Qhi, K_cur, Krev);
    }
#endif
    if (!did_gpu_phase1) {
        // Round r = 0 directly from compact int32_t bus.Q_hat & bus.K_attn (0 full-D ExtField copies!)
        const uint32_t half_D0 = D >> 1U;
        const size_t n_tasks0 = static_cast<size_t>(H) * half_D0;
        std::array<ExtField, 4> f_ev0 = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        {
            const int n_threads =
#if defined(_OPENMP)
                (n_tasks0 >= 64ULL) ? omp_get_max_threads() : 1;
#else
                1;
#endif
            std::vector<std::array<ExtField, 3>> partials(static_cast<size_t>(n_threads),
                                                          {ExtField::zero(), ExtField::zero(), ExtField::zero()});
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
            {
                const int tid =
#if defined(_OPENMP)
                    omp_get_thread_num();
#else
                    0;
#endif
                ExtField loc0 = ExtField::zero();
                ExtField loc1 = ExtField::zero();
                ExtField loc2 = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t ti = 0; ti < static_cast<int64_t>(n_tasks0); ++ti) {
                    const uint32_t h = static_cast<uint32_t>(static_cast<size_t>(ti) / half_D0);
                    const uint32_t cp = static_cast<uint32_t>(static_cast<size_t>(ti) - static_cast<size_t>(h) * half_D0);
                    const uint32_t c0 = 2U * cp;
                    const uint32_t c1 = c0 + 1U;
                    const int32_t* qh_h = bus.Q_hat.data() + static_cast<size_t>(h) * T * D;
                    const int32_t* ka_h = bus.K_attn.data() + static_cast<size_t>(h) * T * D;

                    ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();
                    // Lower-half prefix sum: P_lo[a] = sum_{b=0..a} eq_b[b] * K[h, b, c]
                    ExtField plo0 = ExtField::zero(), plo1 = ExtField::zero();
                    for (uint32_t a = 0; a < Th; ++a) {
                        const int32_t k0i = ka_h[static_cast<size_t>(a) * D + c0];
                        const int32_t k1i = ka_h[static_cast<size_t>(a) * D + c1];
                        if (k0i != 0) plo0 += eq_b[a] * Fp::from_signed(k0i);
                        if (k1i != 0) plo1 += eq_b[a] * Fp::from_signed(k1i);

                        const Fp ql0 = Fp::from_signed(qh_h[static_cast<size_t>(a) * D + c0]);
                        const Fp ql1 = Fp::from_signed(qh_h[static_cast<size_t>(a) * D + c1]);
                        const Fp ql2 = ql1 + (ql1 - ql0);
                        const ExtField plo2 = plo1 + (plo1 - plo0);
                        const ExtField wa = eq_a[a];
                        a0 += wa * (plo0 * ql0);
                        a1 += wa * (plo1 * ql1);
                        a2 += wa * (plo2 * ql2);
                    }
                    // Upper-half suffix sum: P_hi[a] = sum_{b=a+1..T-1} eq_b[b] * K_rev[h, b, c]
                    ExtField suf0 = ExtField::zero(), suf1 = ExtField::zero();
                    for (uint32_t b = Th; b < T; ++b) {
                        const uint32_t b_rev = T - 1U - b;
                        const int32_t k0i = ka_h[static_cast<size_t>(b_rev) * D + c0];
                        const int32_t k1i = ka_h[static_cast<size_t>(b_rev) * D + c1];
                        if (k0i != 0) suf0 += eq_b[b] * Fp::from_signed(k0i);
                        if (k1i != 0) suf1 += eq_b[b] * Fp::from_signed(k1i);
                    }
                    for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                        const uint32_t a = static_cast<uint32_t>(a_s);
                        const uint32_t a_rev = T - 1U - a;
                        const Fp qh0 = Fp::from_signed(qh_h[static_cast<size_t>(a_rev) * D + c0]);
                        const Fp qh1 = Fp::from_signed(qh_h[static_cast<size_t>(a_rev) * D + c1]);
                        const Fp qh2 = qh1 + (qh1 - qh0);
                        const ExtField suf2 = suf1 + (suf1 - suf0);
                        const ExtField wa = eq_a[a];
                        a0 += wa * (suf0 * qh0);
                        a1 += wa * (suf1 * qh1);
                        a2 += wa * (suf2 * qh2);
                        if (a > 0U) {
                            const int32_t k0i = ka_h[static_cast<size_t>(a_rev) * D + c0];
                            const int32_t k1i = ka_h[static_cast<size_t>(a_rev) * D + c1];
                            if (k0i != 0) suf0 += eq_b[a] * Fp::from_signed(k0i);
                            if (k1i != 0) suf1 += eq_b[a] * Fp::from_signed(k1i);
                        }
                    }
                    const ExtField wh = eq_h[h];
                    loc0 += wh * a0;
                    loc1 += wh * a1;
                    loc2 += wh * a2;
                }
                partials[static_cast<size_t>(tid)] = {loc0, loc1, loc2};
            }
            for (const auto& pt : partials) {
                f_ev0[0] += pt[0];
                f_ev0[1] += pt[1];
                f_ev0[2] += pt[2];
            }
            // Degree in c_r is 2 -> exact quadratic extrapolation at X = 3:
            f_ev0[3] = f_ev0[2] * fp_3 - f_ev0[1] * fp_3 + f_ev0[0];
        }
        const ExtField g0 = commit_plain_round(0U, f_ev0);

        // Fold round 0 directly into half_D0 ExtField arrays
        Qlo.resize(static_cast<size_t>(H) * Th * half_D0);
        Qhi.resize(static_cast<size_t>(H) * Th * half_D0);
        K_cur.resize(static_cast<size_t>(H) * T * half_D0);
        Krev.resize(static_cast<size_t>(H) * T * half_D0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(H) * T * half_D0 >= 8192ULL)
#endif
        for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
            const uint32_t h = static_cast<uint32_t>(h_i);
            const int32_t* qh_h = bus.Q_hat.data() + static_cast<size_t>(h) * T * D;
            const int32_t* ka_h = bus.K_attn.data() + static_cast<size_t>(h) * T * D;
            for (uint32_t a = 0; a < Th; ++a) {
                const size_t dst = (static_cast<size_t>(h) * Th + a) * half_D0;
                const int32_t* q_lo_p = qh_h + static_cast<size_t>(a) * D;
                const int32_t* q_hi_p = qh_h + static_cast<size_t>(T - 1U - a) * D;
                for (uint32_t cp = 0; cp < half_D0; ++cp) {
                    const Fp l0 = Fp::from_signed(q_lo_p[2U * cp]);
                    const Fp l1 = Fp::from_signed(q_lo_p[2U * cp + 1U]);
                    Qlo[dst + cp] = ExtField(l0) + g0 * (l1 - l0);
                    const Fp h0 = Fp::from_signed(q_hi_p[2U * cp]);
                    const Fp h1 = Fp::from_signed(q_hi_p[2U * cp + 1U]);
                    Qhi[dst + cp] = ExtField(h0) + g0 * (h1 - h0);
                }
            }
            for (uint32_t b = 0; b < T; ++b) {
                const size_t dst = (static_cast<size_t>(h) * T + b) * half_D0;
                const int32_t* k_p = ka_h + static_cast<size_t>(b) * D;
                const int32_t* kr_p = ka_h + static_cast<size_t>(T - 1U - b) * D;
                for (uint32_t cp = 0; cp < half_D0; ++cp) {
                    const Fp v0 = Fp::from_signed(k_p[2U * cp]);
                    const Fp v1 = Fp::from_signed(k_p[2U * cp + 1U]);
                    K_cur[dst + cp] = ExtField(v0) + g0 * (v1 - v0);
                    const Fp r0 = Fp::from_signed(kr_p[2U * cp]);
                    const Fp r1 = Fp::from_signed(kr_p[2U * cp + 1U]);
                    Krev[dst + cp] = ExtField(r0) + g0 * (r1 - r0);
                }
            }
        }

        // Rounds r = 1 .. l_D - 1 on folded ExtField arrays
        uint32_t cur_D = half_D0;
        for (uint32_t r = 1U; r < l_D; ++r) {
            const uint32_t next_D = cur_D >> 1U;
            const size_t n_tasks = static_cast<size_t>(H) * next_D;
            std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            const int n_threads =
#if defined(_OPENMP)
                (n_tasks >= 64ULL) ? omp_get_max_threads() : 1;
#else
                1;
#endif
            std::vector<std::array<ExtField, 3>> partials(static_cast<size_t>(n_threads),
                                                          {ExtField::zero(), ExtField::zero(), ExtField::zero()});
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
            {
                const int tid =
#if defined(_OPENMP)
                    omp_get_thread_num();
#else
                    0;
#endif
                ExtField loc0 = ExtField::zero(), loc1 = ExtField::zero(), loc2 = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t ti = 0; ti < static_cast<int64_t>(n_tasks); ++ti) {
                    const uint32_t h = static_cast<uint32_t>(static_cast<size_t>(ti) / next_D);
                    const uint32_t cp = static_cast<uint32_t>(static_cast<size_t>(ti) - static_cast<size_t>(h) * next_D);
                    const uint32_t c0 = 2U * cp;
                    const uint32_t c1 = c0 + 1U;
                    const ExtField* ql_h = Qlo.data() + static_cast<size_t>(h) * Th * cur_D;
                    const ExtField* qh_h = Qhi.data() + static_cast<size_t>(h) * Th * cur_D;
                    const ExtField* k_h = K_cur.data() + static_cast<size_t>(h) * T * cur_D;
                    const ExtField* kr_h = Krev.data() + static_cast<size_t>(h) * T * cur_D;

                    ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();
                    ExtField plo0 = ExtField::zero(), plo1 = ExtField::zero();
                    for (uint32_t a = 0; a < Th; ++a) {
                        const ExtField wb = eq_b[a];
                        plo0 += wb * k_h[static_cast<size_t>(a) * cur_D + c0];
                        plo1 += wb * k_h[static_cast<size_t>(a) * cur_D + c1];
                        const ExtField ql0 = ql_h[static_cast<size_t>(a) * cur_D + c0];
                        const ExtField ql1 = ql_h[static_cast<size_t>(a) * cur_D + c1];
                        const ExtField ql2 = ql1 + (ql1 - ql0);
                        const ExtField plo2 = plo1 + (plo1 - plo0);
                        const ExtField wa = eq_a[a];
                        a0 += wa * (plo0 * ql0);
                        a1 += wa * (plo1 * ql1);
                        a2 += wa * (plo2 * ql2);
                    }
                    ExtField suf0 = ExtField::zero(), suf1 = ExtField::zero();
                    for (uint32_t b = Th; b < T; ++b) {
                        const ExtField wb = eq_b[b];
                        suf0 += wb * kr_h[static_cast<size_t>(b) * cur_D + c0];
                        suf1 += wb * kr_h[static_cast<size_t>(b) * cur_D + c1];
                    }
                    for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                        const uint32_t a = static_cast<uint32_t>(a_s);
                        const ExtField qh0 = qh_h[static_cast<size_t>(a) * cur_D + c0];
                        const ExtField qh1 = qh_h[static_cast<size_t>(a) * cur_D + c1];
                        const ExtField qh2 = qh1 + (qh1 - qh0);
                        const ExtField suf2 = suf1 + (suf1 - suf0);
                        const ExtField wa = eq_a[a];
                        a0 += wa * (suf0 * qh0);
                        a1 += wa * (suf1 * qh1);
                        a2 += wa * (suf2 * qh2);
                        if (a > 0U) {
                            const ExtField wb = eq_b[a];
                            suf0 += wb * kr_h[static_cast<size_t>(a) * cur_D + c0];
                            suf1 += wb * kr_h[static_cast<size_t>(a) * cur_D + c1];
                        }
                    }
                    const ExtField wh = eq_h[h];
                    loc0 += wh * a0;
                    loc1 += wh * a1;
                    loc2 += wh * a2;
                }
                partials[static_cast<size_t>(tid)] = {loc0, loc1, loc2};
            }
            for (const auto& pt : partials) {
                f_ev[0] += pt[0];
                f_ev[1] += pt[1];
                f_ev[2] += pt[2];
            }
            f_ev[3] = f_ev[2] * fp_3 - f_ev[1] * fp_3 + f_ev[0];
            const ExtField gr = commit_plain_round(r, f_ev);

            auto fold_last_axis = [&](std::vector<ExtField>& v, size_t rows) {
                std::vector<ExtField> nxt(rows * next_D);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rows * next_D >= 8192ULL)
#endif
                for (int64_t row_i = 0; row_i < static_cast<int64_t>(rows); ++row_i) {
                    const ExtField* src_r = v.data() + static_cast<size_t>(row_i) * cur_D;
                    ExtField* dst_r = nxt.data() + static_cast<size_t>(row_i) * next_D;
                    for (uint32_t cp = 0; cp < next_D; ++cp) {
                        const ExtField v0 = src_r[2U * cp];
                        dst_r[cp] = v0 + gr * (src_r[2U * cp + 1U] - v0);
                    }
                }
                v = std::move(nxt);
            };
            fold_last_axis(Qlo, static_cast<size_t>(H) * Th);
            fold_last_axis(Qhi, static_cast<size_t>(H) * Th);
            fold_last_axis(K_cur, static_cast<size_t>(H) * T);
            fold_last_axis(Krev, static_cast<size_t>(H) * T);
            cur_D = next_D;
        }
        ARCHZKP_CHECK(cur_D == 1U);
    }

    // ------------------------------------------------------------------------
    // Phase 2: b-rounds (r = l_D .. l_D + l_T - 1), O(H * T) via block-triangular recurrence
    // ------------------------------------------------------------------------
    std::vector<ExtField> eq_b_cur = std::move(eq_b);
    std::vector<ExtField> r_b_vec(l_T);
    {
        std::vector<ExtField> S_lo(static_cast<size_t>(H) * Th);
        std::vector<ExtField> D_lo(static_cast<size_t>(H) * Th);
        std::vector<ExtField> S_hi(static_cast<size_t>(H) * Th);
        std::vector<ExtField> D_hi(static_cast<size_t>(H) * Th);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(H) * Th >= 8192ULL)
#endif
        for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
            const size_t base = static_cast<size_t>(h_i) * Th;
            for (uint32_t a = 0; a < Th; ++a) {
                const ExtField slo = eq_a[a] * Qlo[base + a];
                const ExtField shi = eq_a[a] * Qhi[base + a];
                S_lo[base + a] = slo;
                D_lo[base + a] = slo;
                S_hi[base + a] = shi;
                D_hi[base + a] = shi;
            }
        }

        uint32_t cur_B = T;
        uint32_t n_blk = Th;

        // Sub-phase 2A: j = 0 .. l_Th - 1 (binding low l_Th bits of b while b_msb is still free)
        for (uint32_t j = 0U; j < l_Th; ++j) {
            const uint32_t r = l_D + j;
            const uint32_t half_B = cur_B >> 1U;
            const uint32_t half_blk = n_blk >> 1U;

            std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            const int n_threads =
#if defined(_OPENMP)
                (static_cast<size_t>(H) * half_B >= 4096ULL) ? omp_get_max_threads() : 1;
#else
                1;
#endif
            std::vector<std::array<ExtField, 4>> partials(
                static_cast<size_t>(n_threads), {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()});
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
            {
                const int tid =
#if defined(_OPENMP)
                    omp_get_thread_num();
#else
                    0;
#endif
                std::vector<ExtField> a_lo_row(n_blk);
                std::vector<ExtField> a_hi_row(n_blk);
                std::array<ExtField, 4> loc = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
                    const size_t h = static_cast<size_t>(h_i);
                    const ExtField* slo_h = S_lo.data() + h * n_blk;
                    const ExtField* dlo_h = D_lo.data() + h * n_blk;
                    const ExtField* shi_h = S_hi.data() + h * n_blk;
                    const ExtField* dhi_h = D_hi.data() + h * n_blk;

                    // Suffix scan for A_lo[b_rem] = sum_{i > b_rem} S_lo[i] + D_lo[b_rem]
                    ExtField suf = ExtField::zero();
                    for (int32_t i = static_cast<int32_t>(n_blk) - 1; i >= 0; --i) {
                        a_lo_row[static_cast<size_t>(i)] = suf + dlo_h[static_cast<size_t>(i)];
                        suf += slo_h[static_cast<size_t>(i)];
                    }
                    // Prefix scan for A_hi[b_rem] = sum_{i <= b_rem} S_hi[i] - D_hi[b_rem]
                    ExtField pref = ExtField::zero();
                    for (uint32_t i = 0; i < n_blk; ++i) {
                        pref += shi_h[i];
                        a_hi_row[i] = pref - dhi_h[i];
                    }
                    const ExtField tot_hi = pref;

                    const ExtField* k_h = K_cur.data() + h * cur_B;
                    const ExtField* kr_h = Krev.data() + h * cur_B;
                    std::array<ExtField, 4> acc = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};

                    // Lower half: b_msb == 0 (bp in [0, half_blk))
                    for (uint32_t bp = 0; bp < half_blk; ++bp) {
                        const uint32_t b0 = 2U * bp;
                        const uint32_t b1 = b0 + 1U;
                        ExtField w = eq_b_cur[b0], ws = eq_b_cur[b1] - w;
                        ExtField alo = a_lo_row[b0], alos = a_lo_row[b1] - alo;
                        ExtField ahi = a_hi_row[b0], ahis = a_hi_row[b1] - ahi;
                        ExtField kv = k_h[b0], kvs = k_h[b1] - kv;
                        ExtField krv = kr_h[b0], krvs = kr_h[b1] - krv;
                        for (uint32_t k = 0U; k <= d; ++k) {
                            acc[k] += w * (alo * kv + ahi * krv);
                            if (k < d) {
                                w += ws;
                                alo += alos;
                                ahi += ahis;
                                kv += kvs;
                                krv += krvs;
                            }
                        }
                    }
                    // Upper half: b_msb == 1 (bp in [half_blk, half_B)), I_le == 0 -> A_lo == 0, A_hi == tot_hi
                    for (uint32_t bp = half_blk; bp < half_B; ++bp) {
                        const uint32_t b0 = 2U * bp;
                        const uint32_t b1 = b0 + 1U;
                        ExtField w = eq_b_cur[b0], ws = eq_b_cur[b1] - w;
                        ExtField krv = kr_h[b0], krvs = kr_h[b1] - krv;
                        for (uint32_t k = 0U; k <= d; ++k) {
                            acc[k] += w * (tot_hi * krv);
                            if (k < d) {
                                w += ws;
                                krv += krvs;
                            }
                        }
                    }
                    const ExtField wh = eq_h[h];
                    for (uint32_t k = 0U; k <= d; ++k) loc[k] += wh * acc[k];
                }
                partials[static_cast<size_t>(tid)] = loc;
            }
            for (const auto& pt : partials) {
                for (uint32_t k = 0U; k <= d; ++k) f_ev[k] += pt[k];
            }

            const ExtField gr = commit_plain_round(r, f_ev);
            r_b_vec[j] = gr;
            const ExtField om_gr = ext_one - gr;

            // Update block summaries S_lo, D_lo, S_hi, D_hi from n_blk -> half_blk
            std::vector<ExtField> nS_lo(static_cast<size_t>(H) * half_blk);
            std::vector<ExtField> nD_lo(static_cast<size_t>(H) * half_blk);
            std::vector<ExtField> nS_hi(static_cast<size_t>(H) * half_blk);
            std::vector<ExtField> nD_hi(static_cast<size_t>(H) * half_blk);
            std::vector<ExtField> nK(static_cast<size_t>(H) * half_B);
            std::vector<ExtField> nKr(static_cast<size_t>(H) * half_B);
            std::vector<ExtField> nEqb(half_B);
            for (uint32_t bp = 0; bp < half_B; ++bp) {
                const ExtField v0 = eq_b_cur[2U * bp];
                nEqb[bp] = v0 + gr * (eq_b_cur[2U * bp + 1U] - v0);
            }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(H) * half_B >= 4096ULL)
#endif
            for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
                const size_t h = static_cast<size_t>(h_i);
                const ExtField* slo_h = S_lo.data() + h * n_blk;
                const ExtField* dlo_h = D_lo.data() + h * n_blk;
                const ExtField* shi_h = S_hi.data() + h * n_blk;
                const ExtField* dhi_h = D_hi.data() + h * n_blk;
                ExtField* nslo_h = nS_lo.data() + h * half_blk;
                ExtField* ndlo_h = nD_lo.data() + h * half_blk;
                ExtField* nshi_h = nS_hi.data() + h * half_blk;
                ExtField* ndhi_h = nD_hi.data() + h * half_blk;
                for (uint32_t i = 0; i < half_blk; ++i) {
                    const uint32_t i0 = 2U * i;
                    const uint32_t i1 = i0 + 1U;
                    nslo_h[i] = slo_h[i0] + slo_h[i1];
                    ndlo_h[i] = om_gr * (dlo_h[i0] + slo_h[i1]) + gr * dlo_h[i1];
                    nshi_h[i] = shi_h[i0] + shi_h[i1];
                    ndhi_h[i] = om_gr * (dhi_h[i0] + shi_h[i1]) + gr * dhi_h[i1];
                }
                const ExtField* k_h = K_cur.data() + h * cur_B;
                const ExtField* kr_h = Krev.data() + h * cur_B;
                ExtField* nk_h = nK.data() + h * half_B;
                ExtField* nkr_h = nKr.data() + h * half_B;
                for (uint32_t bp = 0; bp < half_B; ++bp) {
                    const ExtField v0 = k_h[2U * bp];
                    nk_h[bp] = v0 + gr * (k_h[2U * bp + 1U] - v0);
                    const ExtField r0 = kr_h[2U * bp];
                    nkr_h[bp] = r0 + gr * (kr_h[2U * bp + 1U] - r0);
                }
            }
            S_lo = std::move(nS_lo);
            D_lo = std::move(nD_lo);
            S_hi = std::move(nS_hi);
            D_hi = std::move(nD_hi);
            K_cur = std::move(nK);
            Krev = std::move(nKr);
            eq_b_cur = std::move(nEqb);
            cur_B = half_B;
            n_blk = half_blk;
        }

        // Sub-phase 2B: final b-round j = l_Th (binding b_msb in {0, 1}, cur_B == 2, n_blk == 1)
        ARCHZKP_CHECK(cur_B == 2U && n_blk == 1U);
        {
            const uint32_t r = l_D + l_Th;
            std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            const ExtField w0 = eq_b_cur[0];
            const ExtField ws = eq_b_cur[1] - w0;
            for (uint32_t h = 0; h < H; ++h) {
                const ExtField wh = eq_h[h];
                ExtField w = w0;
                ExtField alo = D_lo[h];
                const ExtField alos = ExtField::zero() - alo;
                ExtField ahi = S_hi[h] - D_hi[h];
                const ExtField ahis = D_hi[h];  // S_hi[h] - (S_hi[h] - D_hi[h])
                ExtField kv = K_cur[2U * h];
                const ExtField kvs = K_cur[2U * h + 1U] - kv;
                ExtField krv = Krev[2U * h];
                const ExtField krvs = Krev[2U * h + 1U] - krv;
                for (uint32_t k = 0U; k <= d; ++k) {
                    f_ev[k] += wh * (w * (alo * kv + ahi * krv));
                    if (k < d) {
                        w += ws;
                        alo += alos;
                        ahi += ahis;
                        kv += kvs;
                        krv += krvs;
                    }
                }
            }
            const ExtField gr = commit_plain_round(r, f_ev);
            r_b_vec[l_Th] = gr;
            eq_b_cur[0] = eq_b_cur[0] + gr * (eq_b_cur[1] - eq_b_cur[0]);
            eq_b_cur.resize(1);
            std::vector<ExtField> nK(H), nKr(H);
            for (uint32_t h = 0; h < H; ++h) {
                nK[h] = K_cur[2U * h] + gr * (K_cur[2U * h + 1U] - K_cur[2U * h]);
                nKr[h] = Krev[2U * h] + gr * (Krev[2U * h + 1U] - Krev[2U * h]);
            }
            K_cur = std::move(nK);
            Krev = std::move(nKr);
        }
    }

    const ExtField eq_b_end = eq_b_cur[0];

    // ------------------------------------------------------------------------
    // Phase 3: a-rounds (r = l_D + l_T .. l_D + l_T + l_Th - 1), O(H * Th)
    // ------------------------------------------------------------------------
    // Build I_le_a[a] = eval_i_le_mle(bin_lsb(a), r_b_vec) in O(Th)
    std::vector<ExtField> i_le_a = {ExtField::one()};
    for (uint32_t j = 0U; j < l_Th; ++j) {
        const ExtField rb = r_b_vec[j];
        const ExtField om_rb = ext_one - rb;
        const size_t half = i_le_a.size();
        std::vector<ExtField> nxt(half * 2ULL);
        for (size_t i = 0; i < half; ++i) {
            nxt[i] = om_rb * i_le_a[i];
            nxt[i + half] = om_rb + rb * i_le_a[i];
        }
        i_le_a = std::move(nxt);
    }
    {
        const ExtField om_msb = ext_one - r_b_vec[l_Th];
        for (auto& v : i_le_a) v *= om_msb;
    }

    uint32_t cur_A = Th;
    for (uint32_t j = 0U; j < l_Th; ++j) {
        const uint32_t r = l_D + l_T + j;
        const uint32_t half_A = cur_A >> 1U;
        std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        const int n_threads =
#if defined(_OPENMP)
            (static_cast<size_t>(H) * half_A >= 4096ULL) ? omp_get_max_threads() : 1;
#else
            1;
#endif
        std::vector<std::array<ExtField, 4>> partials(
            static_cast<size_t>(n_threads), {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()});
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
        {
            const int tid =
#if defined(_OPENMP)
                omp_get_thread_num();
#else
                0;
#endif
            std::array<ExtField, 4> loc = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
            for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
                const size_t h = static_cast<size_t>(h_i);
                const ExtField wh = eq_h[h] * eq_b_end;
                const ExtField kh = K_cur[h];
                const ExtField krh = Krev[h];
                const ExtField* ql_h = Qlo.data() + h * cur_A;
                const ExtField* qh_h = Qhi.data() + h * cur_A;
                std::array<ExtField, 4> acc = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
                for (uint32_t ap = 0; ap < half_A; ++ap) {
                    const uint32_t a0 = 2U * ap;
                    const uint32_t a1 = a0 + 1U;
                    ExtField wa = eq_a[a0], was = eq_a[a1] - wa;
                    ExtField il = i_le_a[a0], ils = i_le_a[a1] - il;
                    ExtField ql = ql_h[a0], qls = ql_h[a1] - ql;
                    ExtField qh = qh_h[a0], qhs = qh_h[a1] - qh;
                    for (uint32_t k = 0U; k <= d; ++k) {
                        acc[k] += wa * (il * ql * kh + (ext_one - il) * qh * krh);
                        if (k < d) {
                            wa += was;
                            il += ils;
                            ql += qls;
                            qh += qhs;
                        }
                    }
                }
                for (uint32_t k = 0U; k <= d; ++k) loc[k] += wh * acc[k];
            }
            partials[static_cast<size_t>(tid)] = loc;
        }
        for (const auto& pt : partials) {
            for (uint32_t k = 0U; k <= d; ++k) f_ev[k] += pt[k];
        }

        const ExtField gr = commit_plain_round(r, f_ev);
        std::vector<ExtField> nEqa(half_A), nIle(half_A);
        for (uint32_t ap = 0; ap < half_A; ++ap) {
            nEqa[ap] = eq_a[2U * ap] + gr * (eq_a[2U * ap + 1U] - eq_a[2U * ap]);
            nIle[ap] = i_le_a[2U * ap] + gr * (i_le_a[2U * ap + 1U] - i_le_a[2U * ap]);
        }
        std::vector<ExtField> nQlo(static_cast<size_t>(H) * half_A);
        std::vector<ExtField> nQhi(static_cast<size_t>(H) * half_A);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(H) * half_A >= 4096ULL)
#endif
        for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
            const size_t h = static_cast<size_t>(h_i);
            for (uint32_t ap = 0; ap < half_A; ++ap) {
                const size_t s0 = h * cur_A + 2U * ap;
                nQlo[h * half_A + ap] = Qlo[s0] + gr * (Qlo[s0 + 1U] - Qlo[s0]);
                nQhi[h * half_A + ap] = Qhi[s0] + gr * (Qhi[s0 + 1U] - Qhi[s0]);
            }
        }
        eq_a = std::move(nEqa);
        i_le_a = std::move(nIle);
        Qlo = std::move(nQlo);
        Qhi = std::move(nQhi);
        cur_A = half_A;
    }

    const ExtField i_le_end = i_le_a[0];
    const ExtField om_ile_end = ext_one - i_le_end;
    const ExtField eq_ab_end = eq_a[0] * eq_b_end;

    // ------------------------------------------------------------------------
    // Phase 4: h-rounds (r = l_D + l_T + l_Th .. ell - 1), O(H)
    // ------------------------------------------------------------------------
    uint32_t cur_H = H;
    for (uint32_t j = 0U; j < l_H; ++j) {
        const uint32_t r = l_D + l_T + l_Th + j;
        const uint32_t half_H = cur_H >> 1U;
        std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (uint32_t hp = 0; hp < half_H; ++hp) {
            const uint32_t h0 = 2U * hp;
            const uint32_t h1 = h0 + 1U;
            ExtField wh = eq_h[h0], whs = eq_h[h1] - wh;
            ExtField ql = Qlo[h0], qls = Qlo[h1] - ql;
            ExtField qh = Qhi[h0], qhs = Qhi[h1] - qh;
            ExtField kv = K_cur[h0], kvs = K_cur[h1] - kv;
            ExtField krv = Krev[h0], krvs = Krev[h1] - krv;
            for (uint32_t k = 0U; k <= d; ++k) {
                f_ev[k] += (wh * eq_ab_end) * (i_le_end * ql * kv + om_ile_end * qh * krv);
                if (k < d) {
                    wh += whs;
                    ql += qls;
                    qh += qhs;
                    kv += kvs;
                    krv += krvs;
                }
            }
        }
        const ExtField gr = commit_plain_round(r, f_ev);
        for (uint32_t hp = 0; hp < half_H; ++hp) {
            const uint32_t h0 = 2U * hp;
            const uint32_t h1 = h0 + 1U;
            eq_h[hp] = eq_h[h0] + gr * (eq_h[h1] - eq_h[h0]);
            Qlo[hp] = Qlo[h0] + gr * (Qlo[h1] - Qlo[h0]);
            Qhi[hp] = Qhi[h0] + gr * (Qhi[h1] - Qhi[h0]);
            K_cur[hp] = K_cur[h0] + gr * (K_cur[h1] - K_cur[h0]);
            Krev[hp] = Krev[h0] + gr * (Krev[h1] - Krev[h0]);
        }
        cur_H = half_H;
    }

    // 3. Endpoint PSC Y & Masked End Values (identical to prove_gruen_zerocheck)
    const std::array<ExtField, n_priv> end_priv_vals = {
        i_le_end, Qlo[0], Qhi[0], K_cur[0], Krev[0],
    };
    const std::array<ExtField, 1> end_pub_vals = {eq_h[0] * eq_ab_end};

    ZeroCheckOutput out;
    out.endpoint = gammas;
    std::array<ExtField, n_priv> deltas{};
    for (size_t c = 0; c < n_priv; ++c) {
        deltas[c] = pcs.get_mask_value(end_slot_base + static_cast<uint32_t>(c));
    }

    std::array<ExtField, 4> py_evals{};
    std::array<ExtField, n_priv> shifted{};
    for (uint32_t y_val = 0U; y_val <= d_y; ++y_val) {
        const Fp yf = Fp::from_raw_unchecked(y_val);
        for (size_t c = 0; c < n_priv; ++c) shifted[c] = end_priv_vals[c] + deltas[c] * yf;
        py_evals[y_val] = poly.eval_ext(shifted.data(), end_pub_vals.data());
    }
    std::array<ExtField, 4> py_mono{};
    evals_to_monomial_coeffs(std::span<const ExtField>(py_evals.data(), d_y + 1U),
                             std::span<ExtField>(py_mono.data(), d_y + 1U));

    prf.y_coeffs.resize(d_y);
    for (uint32_t k = 1U; k <= d_y; ++k) {
        prf.y_coeffs[k - 1U] = u_y(k) + eps * py_mono[k];
        tr.absorb_ext("zc/yq" + std::to_string(k), prf.y_coeffs[k - 1U]);
    }

    const ExtField beta = squeeze_ext_nonzero_local(tr, "zc/beta");
    {
        ExtField bpow = beta;
        for (uint32_t k = 1U; k <= d_y; ++k) {
            cur += prf.y_coeffs[k - 1U] * bpow;
            bpow *= beta;
        }
    }

    prf.end_values.resize(n_priv);
    out.end_refs.resize(n_priv);
    for (size_t c = 0; c < n_priv; ++c) {
        const ExtField v_hat = end_priv_vals[c] + beta * deltas[c];
        prf.end_values[c] = v_hat;
        out.end_refs[c] = HiddenScalarRef{end_slot_base + static_cast<uint32_t>(c), v_hat, beta};
        tr.absorb_ext("zc/vhat" + std::to_string(c), v_hat);
    }
    const ExtField s0_eval = poly.eval_ext(prf.end_values.data(), end_pub_vals.data());

    // 4. Record Claim 0: U(gamma, beta) + eps * prod_gamma * (pub(C) - C) + eps * S0 - cur == 0
    LinearForm claim0;
    {
        std::vector<ExtField> tails(ell, ExtField::one());
        if (ell >= 2U) {
            for (int r = static_cast<int>(ell) - 2; r >= 0; --r) {
                tails[static_cast<size_t>(r)] = tails[static_cast<size_t>(r + 1)] * gammas[static_cast<size_t>(r + 1)];
            }
        }
        for (uint32_t r = 0; r < ell; ++r) {
            ExtField gpow = gammas[r];
            for (uint32_t k = 1U; k <= d; ++k) {
                claim0.add_mask(u_slot_base + r * d + (k - 1U), tails[r] * gpow);
                gpow *= gammas[r];
            }
        }
        const uint32_t y_base = u_slot_base + ell * d;
        ExtField bpow = ExtField::one();
        for (uint32_t k = 0U; k <= d_y; ++k) {
            claim0.add_mask(y_base + k, bpow);
            bpow *= beta;
        }
    }
    {
        const ExtField scale = -(eps * prod_gamma);
        for (const auto& [slot, coeff] : start_f.mask_terms) {
            claim0.add_mask(slot, scale * coeff);
        }
        for (const auto& tm : start_f.table_terms) {
            claim0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, scale * tm.coeff);
        }
        for (const auto& bm : start_f.bilinear_terms) {
            claim0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, scale * bm.coeff);
        }
    }
    claim0.add_const(eps * s0_eval - cur);
    pcs.add_claim(std::move(claim0));

    // 5. Record leaf claim for PCS-backed private column priv_cols[3] (K_attn)
    for (size_t c = 0; c < n_priv; ++c) {
        if (!priv_cols[c].is_virtual) {
            LinearForm leaf_cl;
            const auto sub_pt = priv_cols[c].endpoint_sub_point(gammas);
            leaf_cl.add_table_eval(priv_cols[c].tree_idx, priv_cols[c].table_id, sub_pt, ExtField::one());
            leaf_cl.add_mask(end_slot_base + static_cast<uint32_t>(c), beta);
            leaf_cl.add_const(-prf.end_values[c]);
            pcs.add_claim(std::move(leaf_cl));
        }
    }

    return {std::move(prf), std::move(out)};
}

// ============================================================================
// 9. Shared Prover/Verifier Constraints Engine (100% Lockstep Transcript & Claims!)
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

    // Zero-copy base-field virtual spans directly into Tree 1's contiguous data_fp_ buffer!
    auto get_u16_fp = [&](U16SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u16_plan.slice(sid);
            return VirtualExtColData{
                {},
                std::span<const Fp>(t1_slice_ptr_fp(*tree1_opt, plan.t1_u16_base + pl.chunk_idx, pl.offset, pl.num_elems),
                                    static_cast<size_t>(pl.num_elems))};
        } else {
            return {};
        }
    };
    auto get_u12_fp = [&](U12SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u12_plan.slice(sid);
            return VirtualExtColData{
                {},
                std::span<const Fp>(t1_slice_ptr_fp(*tree1_opt, plan.t1_u12_base + pl.chunk_idx, pl.offset, pl.num_elems),
                                    static_cast<size_t>(pl.num_elems))};
        } else {
            return {};
        }
    };
    auto get_u8_fp = [&](U8SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u8_plan.slice(sid);
            return VirtualExtColData{
                {},
                std::span<const Fp>(t1_slice_ptr_fp(*tree1_opt, plan.t1_u8_base + pl.chunk_idx, pl.offset, pl.num_elems),
                                    static_cast<size_t>(pl.num_elems))};
        } else {
            return {};
        }
    };
    auto get_fn_idx_fp = [&](FnSliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.fn_plan.slice(sid);
            return VirtualExtColData{
                {},
                std::span<const Fp>(
                    t1_slice_ptr_fp(*tree1_opt, plan.t1_fn_idx_base + pl.chunk_idx, pl.offset, pl.num_elems),
                    static_cast<size_t>(pl.num_elems))};
        } else {
            return {};
        }
    };
    auto get_fn_val_fp = [&](FnSliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.fn_plan.slice(sid);
            return VirtualExtColData{
                {},
                std::span<const Fp>(
                    t1_slice_ptr_fp(*tree1_opt, plan.t1_fn_val_base + pl.chunk_idx, pl.offset, pl.num_elems),
                    static_cast<size_t>(pl.num_elems))};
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

#if defined(ARCHZKP_CUDA_ENABLED)
    struct GpuScratchCleanupGuard {
        bool active = false;
        ~GpuScratchCleanupGuard() {
            if (active) {
                cuda::cuda_iop_release_scratch();
                cuda::cuda_pools_release_scratch();
            }
        }
    } gpu_scratch_guard;
    cuda::ScopedGpuTreeDataCache gpu_tree_cache;
    if constexpr (IsProver) {
        if (pcs.prefer_cuda() && is_cuda_available()) {
            gpu_scratch_guard.active = true;
            uint32_t max_u_ell = 12U;
            for (uint64_t len : plan.u16_plan.chunk_lens) max_u_ell = std::max(max_u_ell, log2_exact_u64(len));
            for (uint64_t len : plan.u12_plan.chunk_lens) max_u_ell = std::max(max_u_ell, log2_exact_u64(len));
            for (uint64_t len : plan.u8_plan.chunk_lens) max_u_ell = std::max(max_u_ell, log2_exact_u64(len));
            for (uint64_t len : plan.fn_plan.chunk_lens) max_u_ell = std::max(max_u_ell, log2_exact_u64(len));
            const uint32_t tbl_emb_ell = log2_exact_u64(static_cast<uint64_t>(tier.R_cap) * D);
            const uint32_t max_u_rebuilt = (max_u_ell >= 30U) ? 3U : 0U;
            const uint64_t peak_vram =
                std::max(cuda::CudaLogUpGkrTree::estimate_vram_bytes(max_u_ell, true, max_u_rebuilt),
                         cuda::CudaLogUpGkrTree::estimate_vram_bytes(tbl_emb_ell, false, 0U)) +
                (1ULL << 30);
            // Cache ONLY the occupied table prefix of Tree 1 (Fp), Tree 2 (Ext), and Tree 3 (Ext) in HBM3e.
            // Skip Tree 0 (static_tree) because ST_W is unused by online ZeroChecks/LogUps.
            auto occupied_prefix_len = [](const JointMatrixLayout& lay, size_t total_len) -> size_t {
                size_t max_end = 0;
                for (const auto& tb : lay.tables) {
                    const size_t end = static_cast<size_t>(tb.row_start * lay.k_data + tb.col_start + tb.num_elems);
                    if (end > max_end) max_end = end;
                }
                return std::min(max_end, total_len);
            };
            // Zero-copy register already-HBM3-resident Tree 0/1/2/3 data directly (0 B PCIe, 0 B extra VRAM!),
            // falling back gracefully to try_cache_{fp,ext} only when a tree was not retained in HBM3.
            if (pcs.tree(0U).device_data_fp() != nullptr) {
                gpu_tree_cache.register_external_fp(pcs.tree(0U).data_fp(), pcs.tree(0U).device_data_fp());
            }
            const auto t1_fp = pcs.tree(1U).data_fp();
            const auto t2_ext = pcs.tree(2U).data_ext();
            const auto t3_ext = pcs.tree(3U).data_ext();
            if (pcs.tree(1U).device_data_fp() != nullptr) {
                gpu_tree_cache.register_external_fp(t1_fp, pcs.tree(1U).device_data_fp());
            } else {
                (void)gpu_tree_cache.try_cache_fp(
                    t1_fp.subspan(0, occupied_prefix_len(pcs.tree(1U).layout(), t1_fp.size())), peak_vram);
            }
            if (pcs.tree(2U).device_data_ext() != nullptr) {
                gpu_tree_cache.register_external_ext(t2_ext, pcs.tree(2U).device_data_ext());
            } else {
                (void)gpu_tree_cache.try_cache_ext(
                    t2_ext.subspan(0, occupied_prefix_len(pcs.tree(2U).layout(), t2_ext.size())), peak_vram);
            }
            if (pcs.tree(3U).device_data_ext() != nullptr) {
                gpu_tree_cache.register_external_ext(t3_ext, pcs.tree(3U).device_data_ext());
            } else {
                (void)gpu_tree_cache.try_cache_ext(
                    t3_ext.subspan(0, occupied_prefix_len(pcs.tree(3U).layout(), t3_ext.size())), peak_vram);
            }
        }
    }
#endif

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

    // Deferred 2D base-field I_le(a, b) virtual vector (allocated only for AttentionPool ZC[15..22], then freed!)
    std::vector<Fp> i_le_fp;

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
        ZeroInitBuf<Fp> iwin_fp, mchk_fp, mchktie_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t kv = static_cast<size_t>(K_pad) * V_pad;
            iwin_fp.reset(kv);
            mchk_fp.reset(kv);
            mchktie_fp.reset(kv);
            Fp* iw_p = iwin_fp.data();
            Fp* mc_p = mchk_fp.data();
            Fp* mt_p = mchktie_fp.data();
            const uint8_t* vv_p = tok.valid_vocab.data();
            const size_t rv_tot = static_cast<size_t>(R_len) * V_pad;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rv_tot >= 16384ULL)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(rv_tot); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t k = static_cast<uint32_t>(uidx / V_pad);
                const uint32_t v = static_cast<uint32_t>(uidx - static_cast<size_t>(k) * V_pad);
                const uint32_t wk = response[k];
                if (v == wk) {
                    iw_p[uidx] = Fp::one();
                }
                if (vv_p[v] == 1U) {
                    mc_p[uidx] = Fp::one();
                    if (v < wk) {
                        mt_p[uidx] = Fp::one();
                    }
                }
            }
            vd = {get_u16_fp(U16_GREEDY_DG_L0), get_u8_fp(U8_GREEDY_DG_L1),
                  VirtualExtColData{{}, iwin_fp.span()}, VirtualExtColData{{}, mchk_fp.span()},
                  VirtualExtColData{{}, mchktie_fp.span()}};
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            b.load_priv(1U).load_priv(0U).sub().store_tmp(0U);
            b.load_priv(2U).load_priv(3U).scale_fp(fp_16).add()
                .load_priv(5U).load_tmp(0U).mul().sub()
                .load_priv(6U).add();
            b.load_priv(4U).load_tmp(0U).mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(3, "s1/greedy_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
        iwin_fp.release();
        mchk_fp.release();
        mchktie_fp.release();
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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd = {get_u16_fp(U16_LIN_Q_YLO), get_u8_fp(U8_LIN_Q_YHI), get_u12_fp(U12_LIN_Q_R),
                  get_u16_fp(U16_LIN_Q_D0), get_u16_fp(U16_LIN_Q_D1), get_u16_fp(U16_LIN_Q_D2)};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, eval_srs12](const ExtField* p, const ExtField*) -> ExtField {
            const auto rels = eval_srs12(p[0], p[2], p[3], p[4], p[1], p[5], p[6], p[7]);
            return horner_batch_ext(rels, eta);
        };
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            bool has_acc = false;
            emit_srs12_gpu_prog_rev(b, has_acc, eta, [](GpuPolyBuilder& gb) { gb.load_priv(0U); },
                                    2U, 3U, 4U, 1U, 5U, 6U, 7);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(6, "s2/lin_q_srs", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd = {get_u16_fp(U16_LIN_Q_YLO), get_u8_fp(U8_LIN_Q_YHI),
                  get_u16_fp(U16_LIN_Y_LO), get_u8_fp(U8_LIN_Y_HI),
                  get_u16_fp(U16_LIN_Y_D0), get_u16_fp(U16_LIN_Y_D1)};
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
        if constexpr (IsProver) {
            const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
            GpuPolyBuilder b;
            // tmp[0] = y, tmp[1] = d
            b.load_priv(6U).load_priv(7U).scale_fp(fp_16).add().add_fp(-fp_23).store_tmp(0U);
            b.load_priv(8U).load_priv(9U).scale_fp(fp_16).add().store_tmp(1U);
            // r[3] = s * d * (y + 2^23)
            b.load_priv(1U).load_tmp(1U).mul().load_tmp(0U).add_fp(fp_23).mul();
            // r[2] = (1 - s) * d * (2^23 - 1 - y)
            b.load_priv(1U).one_minus().load_tmp(1U).mul().const_fp(fp_23m1).load_tmp(0U).sub().mul().horner_step(eta);
            // r[1] = (p[4] + 2^16*p[5] - 2^23 + p[2] + p[3]*p[0]) - (y + (1 - 2*s)*d)
            b.load_priv(4U).load_priv(5U).scale_fp(fp_16).add().add_fp(-fp_23)
                .load_priv(2U).add()
                .load_priv(3U).load_priv(0U).mul().add()
                .load_tmp(0U)
                .const_fp(Fp::one()).load_priv(1U).scale_fp(fp_2).sub().load_tmp(1U).mul().add()
                .sub().horner_step(eta);
            // r[0] = s * (1 - s)
            b.load_priv(1U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(7, "s2/lin_y_clp", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd.reserve(16);
            for (uint32_t k = 0; k < 16U; ++k) {
                vd.push_back(get_u16_fp(static_cast<U16SliceId>(U16_NORM_SG_L0 + k)));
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
        if constexpr (IsProver) {
            const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
            GpuPolyBuilder b;
            // tmp[0]=sg, tmp[1]=rm, tmp[2]=rs, tmp[3]=hh
            b.load_priv(4U).load_priv(5U).scale_fp(fp_16).add().store_tmp(0U);
            b.load_priv(16U).load_priv(17U).scale_fp(fp_16).add().store_tmp(1U);
            b.load_priv(8U).load_priv(9U).scale_fp(fp_16).add().store_tmp(2U);
            b.load_priv(12U).load_priv(13U).scale_fp(fp_16).add().store_tmp(3U);
            // r7 = sg - 1 - rm - gi
            b.load_tmp(0U).add_fp(-Fp::one()).load_tmp(1U).sub()
                .load_priv(18U).load_priv(19U).scale_fp(fp_16).add().sub();
            // r6 = p[3] + hh - p[2]*sg - rm
            b.load_priv(3U).load_tmp(3U).add().load_priv(2U).load_tmp(0U).mul().sub().load_tmp(1U).sub().horner_step(eta);
            // r5 = p[2] - ri
            b.load_priv(2U).load_priv(14U).load_priv(15U).scale_fp(fp_16).add().sub().horner_step(eta);
            // r4 = sg - 2*hh - p[1]
            b.load_tmp(0U).load_tmp(3U).scale_fp(fp_2).sub().load_priv(1U).sub().horner_step(eta);
            // r3 = 2*sg - rs - gs
            b.load_tmp(0U).scale_fp(fp_2).load_tmp(2U).sub()
                .load_priv(10U).load_priv(11U).scale_fp(fp_16).add().sub().horner_step(eta);
            // r2 = p[0] - sg^2 - rs
            b.load_priv(0U).load_tmp(0U).square().sub().load_tmp(2U).sub().horner_step(eta);
            // r1 = sg - 1 - sgm
            b.load_tmp(0U).add_fp(-Fp::one()).load_priv(6U).load_priv(7U).scale_fp(fp_16).add().sub().horner_step(eta);
            // r0 = p[1] * (1 - p[1])
            b.load_priv(1U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd = {
                get_u16_fp(U16_NORM_NM_YLO), get_u8_fp(U8_NORM_NM_YHI), get_u12_fp(U12_NORM_NM_R),
                get_u16_fp(U16_NORM_NM_D0), get_u16_fp(U16_NORM_NM_D1), get_u16_fp(U16_NORM_NM_D2),
                get_u16_fp(U16_NORM_YN_YLO), get_u8_fp(U8_NORM_YN_YHI), get_u12_fp(U12_NORM_YN_R),
                get_u16_fp(U16_NORM_YN_D0), get_u16_fp(U16_NORM_YN_D1),
            };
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            bool has_acc = false;
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [fp_16, fp_23](GpuPolyBuilder& gb) {
                    gb.load_priv(7U).load_priv(8U).scale_fp(fp_16).add().add_fp(-fp_23).load_priv(4U).mul();
                },
                13U, 14U, 15U, 6U, 16U, 17U, -1);
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) { gb.load_priv(1U).load_priv(3U).mul(); },
                7U, 8U, 9U, 5U, 10U, 11U, 12);
            b.load_priv(1U).load_priv(2U).load_priv(0U).mul().sub().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(11, "s3/norm_slot3_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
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

        ZeroInitBuf<Fp> lsb_buf;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t rh = static_cast<size_t>(tier.B_rope) * T * Dh;
            lsb_buf.reset(6ULL * rh);
            Fp* l0 = lsb_buf.data();
            Fp* l1 = l0 + rh;
            Fp* l2 = l1 + rh;
            Fp* l3 = l2 + rh;
            Fp* l4 = l3 + rh;
            Fp* l5 = l4 + rh;
            const auto& pl_ylo = plan.u16_plan.slice(U16_ROPE_Y_LO);
            const auto& pl_yhi = plan.u8_plan.slice(U8_ROPE_Y_HI);
            const Fp* yr_lo_fp = t1_slice_ptr_fp(
                *tree1_opt, plan.t1_u16_base + pl_ylo.chunk_idx, pl_ylo.offset, pl_ylo.num_elems);
            const Fp* yr_hi_fp = t1_slice_ptr_fp(
                *tree1_opt, plan.t1_u8_base + pl_yhi.chunk_idx, pl_yhi.offset, pl_yhi.num_elems);
            const int32_t* ur_p = bus_opt->U_rope.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rh >= 16384ULL)
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(rh); ++ii) {
                const size_t i = static_cast<size_t>(ii);
                l0[i] = Fp::from_signed(ur_p[2 * i]);
                l1[i] = Fp::from_signed(ur_p[2 * i + 1]);
                l2[i] = yr_lo_fp[2 * i];
                l3[i] = yr_hi_fp[2 * i];
                l4[i] = yr_lo_fp[2 * i + 1];
                l5[i] = yr_hi_fp[2 * i + 1];
            }
            vd = {
                VirtualExtColData{{}, std::span<const Fp>(l0, rh)},
                VirtualExtColData{{}, std::span<const Fp>(l1, rh)},
                VirtualExtColData{{}, std::span<const Fp>(l2, rh)},
                VirtualExtColData{{}, std::span<const Fp>(l3, rh)},
                VirtualExtColData{{}, std::span<const Fp>(l4, rh)},
                VirtualExtColData{{}, std::span<const Fp>(l5, rh)},
                get_u16_fp(U16_ROPE_QROT_LO), get_u8_fp(U8_ROPE_QROT_HI),
                get_u16_fp(U16_ROPE_PHI), get_u16_fp(U16_ROPE_LOROT),
                get_u16_fp(U16_ROPE_CR_LO), get_u16_fp(U16_ROPE_SR_LO),
                get_u12_fp(U12_ROPE_R_CROT), get_u12_fp(U12_ROPE_R_SROT),
                get_u16_fp(U16_ROPE_YE_D0), get_u16_fp(U16_ROPE_YE_D1), get_u12_fp(U12_ROPE_R_YE),
                get_u16_fp(U16_ROPE_YO_D0), get_u16_fp(U16_ROPE_YO_D1), get_u12_fp(U12_ROPE_R_YO),
                get_fn_idx_fp(FN_ROPE_COS), get_fn_val_fp(FN_ROPE_COS),
                get_fn_idx_fp(FN_ROPE_SIN), get_fn_val_fp(FN_ROPE_SIN),
            };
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            bool has_acc = false;
            // tmp[2] = c_rot, tmp[3] = s_rot
            b.load_priv(16U).load_priv(2U).scale_fp(fp_16).add().add_fp(-fp_16).store_tmp(2U);
            b.load_priv(17U).load_priv(3U).scale_fp(fp_16).add().add_fp(-fp_16).store_tmp(3U);
            // r_yo[3..0]
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) {
                    gb.load_priv(6U).load_tmp(3U).mul().load_priv(7U).load_tmp(2U).mul().add();
                },
                10U, 11U, 25U, 5U, 23U, 24U, -1);
            // r_ye[3..0]
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) {
                    gb.load_priv(6U).load_tmp(2U).mul().load_priv(7U).load_tmp(3U).mul().sub();
                },
                8U, 9U, 22U, 4U, 20U, 21U, -1);
            // r6 = p[29]*p[1] + 2048 - 4096*s_rot - p[19]
            b.load_priv(29U).load_priv(1U).mul().add_fp(fp_2048)
                .load_tmp(3U).scale_fp(fp_4096).sub().load_priv(19U).sub().horner_step(eta);
            // r5 = p[27]*p[1] + 2048 - 4096*c_rot - p[18]
            b.load_priv(27U).load_priv(1U).mul().add_fp(fp_2048)
                .load_tmp(2U).scale_fp(fp_4096).sub().load_priv(18U).sub().horner_step(eta);
            // r4 = p[3]*(1 - p[3])
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            // r3 = p[2]*(1 - p[2])
            b.load_priv(2U).dup().one_minus().mul().horner_step(eta);
            // r2 = p[28] - (fp_sin_off + p[14])
            b.load_priv(28U).load_priv(14U).add_fp(fp_sin_off).sub().horner_step(eta);
            // r1 = p[26] - (fp_cos_off + p[14])
            b.load_priv(26U).load_priv(14U).add_fp(fp_cos_off).sub().horner_step(eta);
            // r0 = b[0]*p[0] - (2^32*(p[12] + 2^16*p[13]) + 2^16*p[14] + p[15])
            b.load_pub(0U).load_priv(0U).mul()
                .load_priv(12U).load_priv(13U).scale_fp(fp_16).add().scale_fp(fp_32)
                .load_priv(14U).scale_fp(fp_16).add()
                .load_priv(15U).add()
                .sub().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(12, "s3/rope_half_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);
        release_vec(vd);
        lsb_buf.release();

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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd = {
                get_u16_fp(U16_SWI_X_LO), get_u16_fp(U16_SWI_SD0), get_u16_fp(U16_SWI_SD1),
                get_fn_idx_fp(FN_SWI_SILU), get_fn_val_fp(FN_SWI_SILU),
                get_u16_fp(U16_SWI_YLO), get_u8_fp(U8_SWI_YHI), get_u12_fp(U12_SWI_R),
                get_u16_fp(U16_SWI_D0), get_u16_fp(U16_SWI_D1), get_u8_fp(U8_SWI_D2),
            };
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            bool has_acc = false;
            // tmp[2] = x_idx, tmp[3] = s_silu
            b.load_priv(6U).load_priv(2U).scale_fp(fp_16).add().store_tmp(2U);
            b.load_priv(3U).one_minus().load_priv(4U).sub().load_priv(10U).mul()
                .load_priv(4U).load_priv(0U).mul().add().store_tmp(3U);
            // r_srs[3..0]
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) { gb.load_tmp(3U).load_priv(1U).mul(); },
                11U, 12U, 13U, 5U, 14U, 15U, 16);
            // r7 = p[0] - (x_idx - 2^16) + (p[3] - p[4]) * (1 + p[7] + 2^16*p[8])
            b.load_priv(0U).load_tmp(2U).add_fp(-fp_16).sub()
                .load_priv(3U).load_priv(4U).sub()
                .load_priv(7U).load_priv(8U).scale_fp(fp_16).add().add_fp(Fp::one()).mul()
                .add().horner_step(eta);
            // r6 = p[4] * (131071 - x_idx)
            b.load_priv(4U).const_fp(fp_131071).load_tmp(2U).sub().mul().horner_step(eta);
            // r5 = p[3] * x_idx
            b.load_priv(3U).load_tmp(2U).mul().horner_step(eta);
            // r4 = p[9] - x_idx
            b.load_priv(9U).load_tmp(2U).sub().horner_step(eta);
            // r3 = p[3] * p[4]
            b.load_priv(3U).load_priv(4U).mul().horner_step(eta);
            // r2 = p[4]*(1 - p[4])
            b.load_priv(4U).dup().one_minus().mul().horner_step(eta);
            // r1 = p[3]*(1 - p[3])
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            // r0 = p[2]*(1 - p[2])
            b.load_priv(2U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(13, "s3/swiglu_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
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
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            vd = {
                get_u16_fp(U16_ATTN_QH_YLO), get_u8_fp(U8_ATTN_QH_YHI), get_u12_fp(U12_ATTN_QH_R),
                get_u16_fp(U16_ATTN_QH_D0), get_u16_fp(U16_ATTN_QH_D1),
                get_u16_fp(U16_ATTN_OA_YLO), get_u8_fp(U8_ATTN_OA_YHI),
                get_u16_fp(U16_ATTN_RA_L0), get_u16_fp(U16_ATTN_RA_L1), get_u8_fp(U8_ATTN_RA_L2),
                get_u16_fp(U16_ATTN_RG_L0), get_u16_fp(U16_ATTN_RG_L1), get_u8_fp(U8_ATTN_RG_L2),
            };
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
        if constexpr (IsProver) {
            const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
            GpuPolyBuilder b;
            bool has_acc = true;
            // tmp[2] = rem
            b.load_priv(12U).load_priv(13U).scale_fp(fp_16).add().load_priv(14U).scale_fp(fp_32).add().store_tmp(2U);
            // r5 = 2*p[4] - 1 - rem - rg
            b.load_priv(4U).scale_fp(fp_2).add_fp(-Fp::one()).load_tmp(2U).sub()
                .load_priv(15U).load_priv(16U).scale_fp(fp_16).add().load_priv(17U).scale_fp(fp_32).add().sub();
            // r4 = 2*p[3] + (2^24+1)*p[4] - 2*p[4]*(p[10] + 2^16*p[11]) - rem
            b.load_priv(3U).scale_fp(fp_2).load_priv(4U).scale_fp(fp_24p1).add()
                .load_priv(4U).scale_fp(fp_2).load_priv(10U).load_priv(11U).scale_fp(fp_16).add().mul().sub()
                .load_tmp(2U).sub().horner_step(eta);
            // r_qh[3..0]
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) { gb.load_priv(0U).load_priv(1U).mul(); },
                5U, 6U, 7U, 2U, 8U, 9U, -1);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(14, "s4/attn_feat3_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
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

    // Materialize 2D base-field I_le(a, b) virtual vector right before ZC[15..22] (and release immediately after ZC[22])
    if constexpr (IsProver) {
        const size_t tht = static_cast<size_t>(Th) * T;
        i_le_fp.assign(tht, Fp::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tht >= 16384ULL)
#endif
        for (int64_t a_i = 0; a_i < static_cast<int64_t>(Th); ++a_i) {
            const uint32_t a = static_cast<uint32_t>(a_i);
            Fp* row = i_le_fp.data() + static_cast<size_t>(a) * T;
            for (uint32_t b = 0; b <= a; ++b) {
                row[b] = Fp::one();
            }
        }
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
        std::vector<Fp> mmax_lo_fp, mmax_hr_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            mmax_lo_fp.resize(hth);
            mmax_hr_fp.resize(hth);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (hth >= 16384ULL)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(hth); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t h = static_cast<uint32_t>(uidx / Th);
                const uint32_t a = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * Th);
                mmax_lo_fp[uidx] = Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + a]);
                mmax_hr_fp[uidx] = Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + (T - 1U - a)]);
            }
            vd = {
                VirtualExtColData{{}, i_le_fp},
                VirtualExtColData{{}, mmax_lo_fp},
                VirtualExtColData{{}, mmax_hr_fp},
                get_u16_fp(U16_ATTN_DIN_L0), get_u8_fp(U8_ATTN_DIN_L1),
                get_u16_fp(U16_ATTN_DOUT_L0), get_u8_fp(U8_ATTN_DOUT_L1),
                get_u16_fp(U16_ATTN_SQK_L0), get_u16_fp(U16_ATTN_SQK_L1), get_u16_fp(U16_ATTN_SQK_L2),
                get_u16_fp(U16_ATTN_UIDX),
                get_u16_fp(U16_ATTN_DBIG_L0), get_u16_fp(U16_ATTN_DBIG_L1), get_u16_fp(U16_ATTN_DBIG_L2),
                get_fn_idx_fp(FN_ATTN_EXP_TRI), get_fn_val_fp(FN_ATTN_EXP_TRI),
            };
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
        if constexpr (IsProver) {
            const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
            GpuPolyBuilder b;
            // tmp[0] = diff_tj = (2*ile - 1)*(b[0] - b[1])
            b.load_priv(6U).scale_fp(fp_2).add_fp(-Fp::one()).load_pub(0U).load_pub(1U).sub().mul().store_tmp(0U);
            // tmp[1] = mmax_tri = ile*p[7] + (1 - ile)*p[8]
            b.load_priv(6U).load_priv(7U).mul().load_priv(6U).one_minus().load_priv(8U).mul().add().store_tmp(1U);
            // r10 = p[4] - p[0]*(1 - p[3])*p[21]
            b.load_priv(4U).load_priv(0U).load_priv(3U).one_minus().mul().load_priv(21U).mul().sub();
            // r9 = p[20] - (fp_exp_off + p[16])
            b.load_priv(20U).load_priv(16U).add_fp(fp_exp_off).sub().horner_step(eta);
            // r8 = (p[17] + 2^16*p[18] + 2^32*p[19]) - p[3]*(p[2] - 2^16)
            b.load_priv(17U).load_priv(18U).scale_fp(fp_16).add().load_priv(19U).scale_fp(fp_32).add()
                .load_priv(3U).load_priv(2U).add_fp(-fp_16).mul().sub().horner_step(eta);
            // r7 = p[3]*p[16]
            b.load_priv(3U).load_priv(16U).mul().horner_step(eta);
            // r6 = (1 - p[3])*(p[2] - p[16])
            b.load_priv(3U).one_minus().load_priv(2U).load_priv(16U).sub().mul().horner_step(eta);
            // r5 = p[2] - p[0]*(mmax_tri - p[1])
            b.load_priv(2U).load_priv(0U).load_tmp(1U).load_priv(1U).sub().mul().sub().horner_step(eta);
            // r4 = (p[1] + 2^47) - (p[13] + 2^16*p[14] + 2^32*p[15])
            b.load_priv(1U).add_fp(fp_47)
                .load_priv(13U).load_priv(14U).scale_fp(fp_16).add().load_priv(15U).scale_fp(fp_32).add()
                .sub().horner_step(eta);
            // r3 = (p[11] + 2^16*p[12]) - (1 - p[0])*(diff_tj - p[5])
            b.load_priv(11U).load_priv(12U).scale_fp(fp_16).add()
                .load_priv(0U).one_minus().load_tmp(0U).load_priv(5U).sub().mul().sub().horner_step(eta);
            // r2 = (p[9] + 2^16*p[10]) - p[0]*(p[5] - 1 - diff_tj)
            b.load_priv(9U).load_priv(10U).scale_fp(fp_16).add()
                .load_priv(0U).load_priv(5U).add_fp(-Fp::one()).load_tmp(0U).sub().mul().sub().horner_step(eta);
            // r1 = p[3]*(1 - p[3])
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            // r0 = p[0]*(1 - p[0])
            b.load_priv(0U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(15, "s4/attn_tri_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);
        release_vec(vd);
        release_vec(mmax_lo_fp);
        release_vec(mmax_hr_fp);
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
        std::vector<Fp> mmax_hi_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            mmax_hi_fp.resize(hth);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (hth >= 16384ULL)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(hth); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t h = static_cast<uint32_t>(uidx / Th);
                const uint32_t a = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * Th);
                mmax_hi_fp[uidx] = Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + (Th + a)]);
            }
            vd = {
                VirtualExtColData{{}, mmax_hi_fp},
                get_u16_fp(U16_ATTN_SQKD_L0), get_u16_fp(U16_ATTN_SQKD_L1), get_u16_fp(U16_ATTN_SQKD_L2),
                get_u16_fp(U16_ATTN_UIDX_D),
                get_u16_fp(U16_ATTN_DBIGD_L0), get_u16_fp(U16_ATTN_DBIGD_L1), get_u16_fp(U16_ATTN_DBIGD_L2),
                get_fn_idx_fp(FN_ATTN_EXP_DIAG), get_fn_val_fp(FN_ATTN_EXP_DIAG),
            };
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            // tmp[0] = u_d = p[3] - p[0]
            b.load_priv(3U).load_priv(0U).sub().store_tmp(0U);
            // r6 = p[2] - (1 - p[1])*p[12]
            b.load_priv(2U).load_priv(1U).one_minus().load_priv(12U).mul().sub();
            // r5 = p[11] - (fp_exp_off + p[7])
            b.load_priv(11U).load_priv(7U).add_fp(fp_exp_off).sub().horner_step(eta);
            // r4 = (p[8] + 2^16*p[9] + 2^32*p[10]) - p[1]*(u_d - 2^16)
            b.load_priv(8U).load_priv(9U).scale_fp(fp_16).add().load_priv(10U).scale_fp(fp_32).add()
                .load_priv(1U).load_tmp(0U).add_fp(-fp_16).mul().sub().horner_step(eta);
            // r3 = p[1]*p[7]
            b.load_priv(1U).load_priv(7U).mul().horner_step(eta);
            // r2 = (1 - p[1])*(u_d - p[7])
            b.load_priv(1U).one_minus().load_tmp(0U).load_priv(7U).sub().mul().horner_step(eta);
            // r1 = (p[0] + 2^47) - (p[4] + 2^16*p[5] + 2^32*p[6])
            b.load_priv(0U).add_fp(fp_47)
                .load_priv(4U).load_priv(5U).scale_fp(fp_16).add().load_priv(6U).scale_fp(fp_32).add()
                .sub().horner_step(eta);
            // r0 = p[1]*(1 - p[1])
            b.load_priv(1U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(16, "s4/attn_diag_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, nullptr, {}, vd);
        release_vec(vd);
        release_vec(mmax_hi_fp);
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
        std::vector<Fp> bthi_fp, sqkd_ext_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            bthi_fp.resize(T);
            for (uint32_t t = 0; t < T; ++t) bthi_fp[t] = (t >= Th) ? Fp::one() : Fp::zero();
            const size_t ht_tot = static_cast<size_t>(tier.B_attn) * T;
            sqkd_ext_fp.resize(ht_tot);
            const Fp* sqkd_fp = t1_slice_ptr_fp(
                *tree1_opt, T1_ATTN_SQK_DIAG, 0ULL, static_cast<uint64_t>(tier.B_attn) * Th);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (ht_tot >= 16384ULL)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(ht_tot); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t h = static_cast<uint32_t>(uidx / T);
                const uint32_t t = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * T);
                sqkd_ext_fp[uidx] = sqkd_fp[static_cast<size_t>(h) * Th + (t & (Th - 1U))];
            }
            vd = {VirtualExtColData{{}, bthi_fp}, VirtualExtColData{{}, sqkd_ext_fp},
                  get_u16_fp(U16_ATTN_DPK_L0), get_u8_fp(U8_ATTN_DPK_L1)};
        }
        const Fp fp_tm1 = Fp::from_raw_unchecked(T - 1U);
        const ExtField ext_tm1(fp_tm1);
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            // tmp[0] = om_btri = 1 - p[2], tmp[1] = om_bthi = 1 - p[5]
            b.load_priv(2U).one_minus().store_tmp(0U);
            b.load_priv(5U).one_minus().store_tmp(1U);
            // r6 = (p[7] + 2^16*p[8]) - p[2]*(b[0] - p[1] - p[5])
            b.load_priv(7U).load_priv(8U).scale_fp(fp_16).add()
                .load_priv(2U).load_pub(0U).load_priv(1U).sub().load_priv(5U).sub().mul().sub();
            // r5 = p[2]*(p[4] - (om_bthi*p[1] + p[5]*(T-1 - p[1])))
            b.load_priv(2U).load_priv(4U)
                .load_tmp(1U).load_priv(1U).mul()
                .load_priv(5U).const_fp(fp_tm1).load_priv(1U).sub().mul().add()
                .sub().mul().horner_step(eta);
            // r4 = p[2]*(p[3] - (om_bthi*b[0] + p[5]*(T-1 - b[0])))
            b.load_priv(2U).load_priv(3U)
                .load_tmp(1U).load_pub(0U).mul()
                .load_priv(5U).const_fp(fp_tm1).load_pub(0U).sub().mul().add()
                .sub().mul().horner_step(eta);
            // r3 = om_btri*(p[0] - p[6])
            b.load_tmp(0U).load_priv(0U).load_priv(6U).sub().mul().horner_step(eta);
            // r2 = om_btri*(p[1] - b[0])
            b.load_tmp(0U).load_priv(1U).load_pub(0U).sub().mul().horner_step(eta);
            // r1 = om_bthi*om_btri
            b.load_tmp(1U).load_tmp(0U).mul().horner_step(eta);
            // r0 = p[2]*om_btri
            b.load_priv(2U).load_tmp(0U).mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(17, "s4/attn_row_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, nullptr, {}, vd);
        release_vec(vd);
        release_vec(bthi_fp);
        release_vec(sqkd_ext_fp);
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
    // Prover uses exact O(B_attn * T * D) prefix/suffix contraction (100% wire- & transcript-identical!).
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

        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [ext_one](const ExtField* p, const ExtField* b) -> ExtField {
            return b[0] * (p[0] * p[1] * p[3] + (ext_one - p[0]) * p[2] * p[4]);
        };

        ZeroCheckOutput zout;
        if constexpr (IsProver) {
            auto [zp, zo] = prove_attn_qk_tri_contracted(
                tier, T, tau_qk, priv, pub, poly, start_f, *bus_opt, pcs, tr);
            proof_inout.zc_proofs[18] = std::move(zp);
            zout = std::move(zo);
        } else {
            zout = run_zc(18, "s4/attn_qk_tri", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f);
        }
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

        ZeroInitBuf<Fp> qhd_fp, kd_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            const size_t sz = hth * D;
            qhd_fp.reset(sz);
            kd_fp.reset(sz);
            Fp* qhd_p = qhd_fp.data();
            Fp* kd_p = kd_fp.data();
            const int32_t* qh_src = bus_opt->Q_hat.data();
            const int32_t* ka_src = bus_opt->K_attn.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384ULL)
#endif
            for (int64_t ha_i = 0; ha_i < static_cast<int64_t>(hth); ++ha_i) {
                const size_t ha = static_cast<size_t>(ha_i);
                const uint32_t h = static_cast<uint32_t>(ha / Th);
                const uint32_t a = static_cast<uint32_t>(ha - static_cast<size_t>(h) * Th);
                const size_t dst = ha * D;
                const size_t src = (static_cast<size_t>(h) * T + (Th + a)) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    qhd_p[dst + c] = Fp::from_signed(qh_src[src + c]);
                    kd_p[dst + c] = Fp::from_signed(ka_src[src + c]);
                }
            }
            vd = {VirtualExtColData{{}, qhd_fp.span()}, VirtualExtColData{{}, kd_fp.span()}};
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField { return b[0] * p[0] * p[1]; };
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            b.load_pub(0U).load_priv(0U).mul().load_priv(1U).mul();
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(19, "s4/attn_qk_diag", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f, {}, vd);
        release_vec(vd);
        qhd_fp.release();
        kd_fp.release();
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

        const std::array<VirtualExtColData, 1> vd = {VirtualExtColData{{}, i_le_fp}};
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 2U;
        poly.eval_ext = [ext_one, tau_t_hi](const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField om_hi = ext_one - tau_t_hi;
            const ExtField w_t = om_hi * b[1] * p[0] + tau_t_hi * b[2] * (ext_one - p[0]);
            return b[0] * w_t * p[1];
        };
        if constexpr (IsProver) {
            const ExtField om_hi = ext_one - tau_t_hi;
            GpuPolyBuilder b;
            b.load_pub(0U)
                .const_ext(om_hi).load_pub(1U).mul().load_priv(0U).mul()
                .const_ext(tau_t_hi).load_pub(2U).mul().load_priv(0U).one_minus().mul()
                .add().mul().load_priv(1U).mul();
            poly.gpu_prog = std::move(b).build();
        }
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
            const ExtField* vs_ext = t2_table_ptr_ext(*tree2_opt, T2_V_STAR_ATTN);
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            const size_t ht = static_cast<size_t>(tier.B_attn) * T;
            const Fp* ed_fp = t1_slice_ptr_fp(*tree1_opt, T1_ATTN_E_DIAG, 0ULL, hth);
            const auto eq_d = build_eq_table_local(tau_diag);
            vstar_hi_v.resize(hth);
            vstar_rev_v.resize(ht);
            ExtField s_diag = ExtField::zero();
            {
                const int n_threads =
#if defined(_OPENMP)
                    (hth >= 16384ULL) ? omp_get_max_threads() : 1;
#else
                    1;
#endif
                std::vector<ExtField> partials(static_cast<size_t>(n_threads), ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
                {
                    const int tid =
#if defined(_OPENMP)
                        omp_get_thread_num();
#else
                        0;
#endif
                    ExtField loc = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                    for (int64_t idx = 0; idx < static_cast<int64_t>(hth); ++idx) {
                        const size_t uidx = static_cast<size_t>(idx);
                        const uint32_t h = static_cast<uint32_t>(uidx / Th);
                        const uint32_t a = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * Th);
                        const ExtField v = vs_ext[static_cast<size_t>(h) * T + (Th + a)];
                        vstar_hi_v[uidx] = v;
                        loc += (eq_d[uidx] * ed_fp[uidx]) * v;
                    }
                    partials[static_cast<size_t>(tid)] = loc;
                }
                for (const ExtField& p : partials) s_diag += p;
            }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (ht >= 16384ULL)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(ht); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t h = static_cast<uint32_t>(uidx / T);
                const uint32_t b = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * T);
                vstar_rev_v[uidx] = vs_ext[static_cast<size_t>(h) * T + (T - 1U - b)];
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
            release_vec(vstar_hi_v);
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
                VirtualExtColData{{}, i_le_fp}, VirtualExtColData{vstar_rev_v},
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
            if constexpr (IsProver) {
                const ExtField om_hi = ext_one - tau_t_hi;
                GpuPolyBuilder b;
                b.load_pub(0U)
                    .const_ext(om_hi).load_pub(1U).mul().load_priv(0U).mul().load_priv(2U).mul()
                    .const_ext(tau_t_hi).load_pub(2U).mul().load_priv(0U).one_minus().mul().load_priv(3U).mul()
                    .add().mul().load_priv(1U).mul();
                poly.gpu_prog = std::move(b).build();
            }
            const auto zout = run_zc(22, "s4/attn_av_tri", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_tri, {}, vd);
            release_vec(vstar_rev_v);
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
        release_vec(i_le_fp);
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
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            b.load_priv(0U).one_minus().store_tmp(0U)
                .load_tmp(0U).load_priv(2U).mul()
                .load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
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
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_scratch_guard.active) {
            gpu_tree_cache.release();
            cuda::cuda_iop_release_scratch();
            cuda::cuda_pools_release_scratch();
        }
#endif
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
    authenticate_tokenizer_spec(tok, model.tier);
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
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
    authenticate_tokenizer_spec(tok, tier);
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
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
