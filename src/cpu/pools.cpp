#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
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

void FlatPackPlan::append_jagged_tail(uint64_t exact_elems,
                                      uint32_t& chunk_idx_out,
                                      uint64_t& offset_out,
                                      uint64_t max_chunk_elems) {
    ARCHZKP_CHECK(exact_elems >= 1ULL && is_pow2_u64(max_chunk_elems));
    constexpr uint64_t kMaxDedicatedChunkElems = 1ULL << 46;
    uint32_t best = UINT32_MAX;
    uint64_t best_used = UINT64_MAX;
    for (size_t c = 0; c < chunk_used.size(); ++c) {
        if (chunk_used[c] + exact_elems <= max_chunk_elems && chunk_used[c] < best_used) {
            best = static_cast<uint32_t>(c);
            best_used = chunk_used[c];
        }
    }
    if (best == UINT32_MAX) {
        best = static_cast<uint32_t>(chunk_used.size());
        chunk_used.push_back(0ULL);
        chunk_lens.push_back(0ULL);
    }
    chunk_idx_out = best;
    offset_out = chunk_used[best];
    chunk_used[best] += exact_elems;
    const uint64_t new_len = next_pow2_u64(chunk_used[best]);
    ARCHZKP_CHECK(new_len <= kMaxDedicatedChunkElems);
    chunk_lens[best] = new_len;
    const uint32_t new_log2 = log2_exact_u64(new_len);
    for (auto& pl : slices) {
        if (pl.chunk_idx == best) {
            pl.log2_chunk = new_log2;
        }
    }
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

inline bool host_memory_tight_for_trim(uint32_t T) noexcept {
    if (T >= 512U) return true;
#if defined(__linux__)
    bool have_avail = false;
    uint64_t avail_bytes = 0ULL;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                const uint64_t avail_kib = std::strtoull(line + 13, nullptr, 10);
                avail_bytes = (avail_kib <= (std::numeric_limits<uint64_t>::max() >> 10U))
                                  ? (avail_kib << 10U)
                                  : std::numeric_limits<uint64_t>::max();
                have_avail = true;
                break;
            }
        }
        std::fclose(f);
    }
    auto read_cgroup_u64 = [](const char* path, uint64_t& out) noexcept -> bool {
        FILE* f = std::fopen(path, "r");
        if (f == nullptr) return false;
        char buf[64];
        const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
        std::fclose(f);
        if (!ok) return false;
        const char* p = buf;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p < '0' || *p > '9') return false;
        uint64_t val = 0ULL;
        while (*p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            val = val * 10ULL + d;
            ++p;
        }
        out = val;
        return true;
    };
    auto apply_cgroup_cap = [&](const char* max_path, const char* cur_path) noexcept {
        uint64_t lim = 0ULL;
        uint64_t cur = 0ULL;
        if (read_cgroup_u64(max_path, lim) && lim < (1ULL << 60U) && read_cgroup_u64(cur_path, cur)) {
            const uint64_t cg_avail = (lim > cur) ? (lim - cur) : 0ULL;
            avail_bytes = have_avail ? std::min<uint64_t>(avail_bytes, cg_avail) : cg_avail;
            have_avail = true;
        }
    };
    apply_cgroup_cap("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current");
    apply_cgroup_cap("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                     "/sys/fs/cgroup/memory/memory.usage_in_bytes");
    // Only invoke synchronous MADV_DONTNEED / malloc_trim when available RAM (capped by cgroup) < 32 GiB.
    // Otherwise HugepageExtentPool automatically retains <= 16 GiB warm 2 MiB hugepages
    // for zero-fault reuse across Batch=B and avoids ~150 ms TLB shootdowns per proof.
    return !have_avail || avail_bytes < (32ULL << 30U);
#else
    return false;
#endif
}

struct RetainedI32Buf {
    UninitVector<int32_t> pooled;
    std::vector<int32_t> std_vec;

    std::span<const int32_t> span() const noexcept {
        return !pooled.empty() ? std::span<const int32_t>(pooled) : std::span<const int32_t>(std_vec);
    }

    void retain_from(UninitVector<int32_t>& src, bool copy_out_of_pool) {
        if (!copy_out_of_pool) {
            pooled = std::move(src);
            release_vec(std_vec);
            return;
        }
        release_vec(pooled);
        const size_t n = src.size();
        std_vec.resize(n);
        if (n > 0ULL) {
            const size_t bytes = n * sizeof(int32_t);
#if defined(_OPENMP)
            if (bytes >= (2ULL << 20)) {
                constexpr size_t kChunk = 2ULL << 20;
                const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
                auto* dst = reinterpret_cast<uint8_t*>(std_vec.data());
                const auto* sp = reinterpret_cast<const uint8_t*>(src.data());
#pragma omp parallel for schedule(static)
                for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
                    const size_t off = static_cast<size_t>(ci) * kChunk;
                    const size_t len = std::min(kChunk, bytes - off);
                    std::memcpy(dst + off, sp + off, len);
                }
            } else
#endif
            {
                std::memcpy(std_vec.data(), src.data(), bytes);
            }
        }
    }

    void release() noexcept {
        release_vec(pooled);
        release_vec(std_vec);
    }
};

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

// Authenticated tokenizer helpers live in archzkp::detail below so protocol.cpp & pools.cpp share
// a single unforgeable authentication + online I/O validation path without duplicate BLAKE2b hashing.

inline Seed256 derive_online_tree_seed(const Seed256& base, std::string_view tag) {
    std::string msg("AZKP_ONLINE_TREE_KDF_V2:");
    msg.append(tag);
    return blake3_256_keyed(
        base,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(msg.data()), msg.size()));
}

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
    if (total_elems <= (1ULL << 20)) return 1ULL << 16;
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

std::vector<ExtField> fold_i32_bc(std::span<const int32_t> src,
                                  uint32_t A,
                                  uint32_t B,
                                  uint32_t C,
                                  std::span<const ExtField> eq_b,
                                  std::span<const ExtField> eq_c,
                                  bool prefer_cuda,
                                  std::span<const uint32_t> active_ids = {}) {
    ARCHZKP_CHECK(src.size() == static_cast<size_t>(A) * B * C);
    std::vector<ExtField> out(A, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && src.size() >= 16384ULL && is_cuda_available() &&
        cuda::cuda_pools_free_vram_bytes() >= 64ULL * 1024ULL * 1024ULL) {
        cuda::cuda_auth_fold_i32_bc(src, A, B, C, eq_b, eq_c, out, active_ids);
        return out;
    }
#else
    (void)prefer_cuda;
#endif

    const size_t count = active_ids.empty() ? static_cast<size_t>(A) : active_ids.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 32U)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(count); ++idx) {
        const uint32_t a = active_ids.empty() ? static_cast<uint32_t>(idx) : active_ids[static_cast<size_t>(idx)];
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

std::vector<ExtField> fold_ext_b(std::span<const ExtField> src,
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
inline int64_t sat_round_shift12_elem(int64_t acc,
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
    return y;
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

// ============================================================================
// 4. OnlinePoolPlan Table Registrations & Symbolic Shape Metadata
// ============================================================================

std::vector<FlatSliceSpec> build_u16_slice_specs(const TierConfig& t,
                                                 const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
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
                                                const SessionDims& sdims) {
    const uint64_t D = t.D;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    std::vector<FlatSliceSpec> s(NUM_U8_SLICES);
    auto set = [&](U8SliceId id, uint64_t n) { s[id] = FlatSliceSpec{static_cast<uint32_t>(id), n}; };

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

std::vector<JaggedTableSpec> build_tree1_jagged_specs(const TierConfig& t,
                                                      const TokenizerDims& tok_dims,
                                                      const SessionDims& sdims,
                                                      const OnlinePoolPlan& plan) {
    const uint64_t D = t.D;
    const uint64_t Dh = D / 2ULL;
    const uint64_t T = sdims.T;
    const uint64_t Th = T / 2ULL;
    const uint64_t kv_exact = static_cast<uint64_t>(sdims.K_pad) * tok_dims.V_tok;

    std::vector<JaggedTableSpec> specs;
    specs.reserve(plan.t1_total_tables);
    auto add = [&](std::string name, uint64_t exact_elems, uint32_t explicit_log2 = 0U) {
        const uint32_t id = static_cast<uint32_t>(specs.size());
        specs.push_back(JaggedTableSpec::make(id, std::move(name), exact_elems, explicit_log2));
    };

    // 0..4: Step 1 (Z_logit_k shrunk to exact public K_pad * V_tok!)
    add("o1/X", static_cast<uint64_t>(t.S_cap) * T * D);
    add("o1/wid_emb", static_cast<uint64_t>(t.B_emb_max) * T);
    add("o1/Y_emb", static_cast<uint64_t>(t.B_emb_max) * T * D);
    add("o1/Z_logit_k", kv_exact);
    add("o1/z_star_k", sdims.K_pad);

    // 5..8: Step 2
    add("o1/Acc_lin", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/Res_lin", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/lin_q_s", static_cast<uint64_t>(t.N_lin) * T * D);
    add("o1/lin_y_s", static_cast<uint64_t>(t.N_lin) * T * D);

    // 9..17: Step 3A
    add("o1/U_norm", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/U_eff", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/sigma_part", static_cast<uint64_t>(t.B_norm) * T);
    add("o1/r_slot", static_cast<uint64_t>(t.B_norm) * T);
    add("o1/Sigma_grp", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/b_odd", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/r_inv", static_cast<uint64_t>(t.G_norm) * T);
    add("o1/norm_nm_s", static_cast<uint64_t>(t.B_norm) * T * D);
    add("o1/norm_yn_s", static_cast<uint64_t>(t.B_norm) * T * D);

    // 18..22: Step 3B
    add("o1/U_rope", static_cast<uint64_t>(t.B_rope) * T * D);
    add("o1/rope_cr_hi", static_cast<uint64_t>(t.B_rope) * T * Dh);
    add("o1/rope_sr_hi", static_cast<uint64_t>(t.B_rope) * T * Dh);
    add("o1/rope_ye_s", static_cast<uint64_t>(t.B_rope) * T * Dh);
    add("o1/rope_yo_s", static_cast<uint64_t>(t.B_rope) * T * Dh);

    // 23..28: Step 3C
    add("o1/U_gate", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/V_up", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_x_hi", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_s_neg", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_s_pos", static_cast<uint64_t>(t.B_swiglu) * T * D);
    add("o1/swi_y_s", static_cast<uint64_t>(t.B_swiglu) * T * D);

    // 29..47: Step 4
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

    // 48..55: Multiplicities (unified T_u16 only; jagged K_pad * V_tok greedy limbs appended to u16/u8 chunks!)
    add("o1/m_emb", static_cast<uint64_t>(t.R_cap) * D);
    add("o1/m_lin_src_x", t.S_cap);
    add("o1/m_lin_wid", t.R_cap);
    add("o1/m_lin_slot", t.N_lin);
    add("o1/m_norm_grp", t.G_norm);
    add("o1/m_attn_peak", static_cast<uint64_t>(t.B_attn) * Th * T);
    add("o1/m_bus_reads", t.S_cap);
    add("o1/m_u16", T_U16_SIZE);

    ARCHZKP_CHECK(specs.size() == T1_NUM_DIRECT_TABLES);

    // Packed range chunks (exact chunk_used packed contiguously, zero power-of-2 chunk slack!)
    for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
        add("o1/u16_c" + std::to_string(c), plan.u16_plan.chunk_used[c],
            log2_exact_u64(plan.u16_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
        add("o1/u12_c" + std::to_string(c), plan.u12_plan.chunk_used[c],
            log2_exact_u64(plan.u12_plan.chunk_lens[c]));
    }
    for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
        add("o1/u8_c" + std::to_string(c), plan.u8_plan.chunk_used[c],
            log2_exact_u64(plan.u8_plan.chunk_lens[c]));
    }

    ARCHZKP_CHECK(specs.size() == plan.t1_total_tables);
    return specs;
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

    add("o2/m_fn_push", {T_FN_TOTAL_SIZE});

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
    const uint64_t kv_exact = static_cast<uint64_t>(sdims.K_pad) * tok_dims.V_tok;
    plan.u16_plan = FlatPackPlan::build(build_u16_slice_specs(tier, sdims));
    plan.u16_plan.append_jagged_tail(kv_exact, plan.dg_l0_chunk, plan.dg_l0_offset);
    plan.u12_plan = FlatPackPlan::build(build_u12_slice_specs(tier, sdims));
    plan.u8_plan = FlatPackPlan::build(build_u8_slice_specs(tier, sdims));
    plan.u8_plan.append_jagged_tail(kv_exact, plan.dg_l1_chunk, plan.dg_l1_offset);

    uint32_t cur = T1_NUM_DIRECT_TABLES;
    plan.t1_u16_base = cur;
    cur += static_cast<uint32_t>(plan.u16_plan.num_chunks());
    plan.t1_u12_base = cur;
    cur += static_cast<uint32_t>(plan.u12_plan.num_chunks());
    plan.t1_u8_base = cur;
    cur += static_cast<uint32_t>(plan.u8_plan.num_chunks());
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

    // Canonical 24 ZeroChecks (ZC[12/13/15/16] slimmed by removing committed fn_idx columns)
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
        {ZeroCheckMode::POINTWISE, l_Brope + l_T + l_D2,         3U, 3U, 28U},  // 12: s3/rope_half_pw
        {ZeroCheckMode::POINTWISE, l_Bswi + l_T + l_D,           3U, 3U, 16U},  // 13: s3/swiglu_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_T + l_D,          3U, 3U, 18U},  // 14: s4/attn_feat3_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_Th + l_T,         3U, 3U, 21U},  // 15: s4/attn_tri_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_Th,               2U, 2U, 12U},  // 16: s4/attn_diag_pw
        {ZeroCheckMode::POINTWISE, l_Battn + l_T,                3U, 3U,  9U},  // 17: s4/attn_row_pw
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T + l_D,   3U, 3U,  5U},  // 18: s4/attn_qk_tri
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_D,         3U, 2U,  2U},  // 19: s4/attn_qk_diag
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T,         3U, 2U,  2U},  // 20: s4/attn_z_sum
        {ZeroCheckMode::EQ_EVAL,   l_Battn + l_Th,               2U, 2U,  2U},  // 21: s4/attn_av_diag
        {ZeroCheckMode::SUM,       l_Battn + l_Th + l_T,         3U, 3U,  4U},  // 22: s4/attn_av_tri
        {ZeroCheckMode::POINTWISE, l_S,                          2U, 2U,  3U},  // 23: s5/bus_inact
    }};

    // Unified T_u16 query log2 sizes (MSB-paired anti-wrap folds (x, s*x) into 1 tree of depth l+1;
    // jagged K_pad * V_tok dg_l0 / dg_l1 are already packed inside u16_plan / u8_plan with 0 extra GKR trees!):
    std::vector<uint32_t> u16_unified_logs;
    u16_unified_logs.reserve(plan.u16_plan.num_chunks() +
                             plan.u12_plan.num_chunks() + plan.u8_plan.num_chunks());
    for (uint64_t len : plan.u16_plan.chunk_lens) {
        u16_unified_logs.push_back(log2_exact_u64(len));
    }
    for (uint64_t len : plan.u12_plan.chunk_lens) {
        u16_unified_logs.push_back(log2_exact_u64(len) + 1U);  // MSB-paired (x, 16*x)
    }
    for (uint64_t len : plan.u8_plan.chunk_lens) {
        u16_unified_logs.push_back(log2_exact_u64(len) + 1U);  // MSB-paired (x, 256*x)
    }

    // Canonical 10 LogUp-GKRs (LU[0..8] structural + LU[9] unified T_u16)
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
        {std::move(u16_unified_logs), log2_exact_u64(T_U16_SIZE)},                         // 9: lu_u16_unified
    }};

    // II.4 LogUp* pushforward indexed lookup metadata over T_fn (2^19):
    //   SwiGLU SiLU + MSB-paired RoPE (cos, sin) + Attn tri exp18 + Attn diag exp18
    plan.lu_fn_meta = {
        {l_Bswi + l_T + l_D, 1U + l_Brope + l_T + l_D2,
         l_Battn + l_Th + l_T, l_Battn + l_Th},
        log2_exact_u64(T_FN_TOTAL_SIZE),
    };

    // Build deterministic JointMatrixLayouts for Trees 0 (static 1/8), 1 (Jagged, online 1/4), 2 & 3 (online 1/4)
    plan.tree0_layout = build_static_master_layout(tier, replica_max_openings, regime);

    const uint64_t b_tail_onl = static_cast<uint64_t>(regime.per_opening_blinding_slots_for(/*is_online=*/true));
    const auto t1_specs = build_tree1_jagged_specs(tier, tok_dims, sdims, plan);
    uint64_t t1_elems = 0ULL;
    for (const auto& sp : t1_specs) t1_elems += sp.exact_elems;
    const uint64_t t1_k_data = choose_tree1_k_data(t1_elems);
    plan.jagged_t1 = JaggedPackPlan::build(t1_specs, t1_k_data);
    const auto t1_block_regs = build_jagged_row_block_registrations(plan.jagged_t1.m_rows_packed, t1_k_data);

    const auto t2_regs = build_tree2_regs(tier, sdims);
    uint64_t t2_elems = 0ULL;
    for (const auto& r : t2_regs) t2_elems += r.num_elems;
    plan.tree2_layout = JointMatrixLayout::build(
        /*tree_id=*/2U, /*is_ext=*/true, t2_regs, choose_tree2_k_data(t2_elems), b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL, /*has_static_ood_anchor=*/false, /*use_online_rate=*/true);

    const auto t3_regs = build_tree3_regs(tier);
    uint64_t t3_elems = 0ULL;
    for (const auto& r : t3_regs) t3_elems += r.num_elems;
    plan.tree3_layout = JointMatrixLayout::build(
        /*tree_id=*/3U, /*is_ext=*/true, t3_regs, choose_tree3_k_data(t3_elems), b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL, /*has_static_ood_anchor=*/false, /*use_online_rate=*/true);

    const auto t1_probe = JointMatrixLayout::build(
        /*tree_id=*/1U, /*is_ext=*/false, t1_block_regs, t1_k_data, b_tail_onl,
        regime, /*attach_periodic_mask=*/false, 0ULL, /*has_static_ood_anchor=*/false, /*use_online_rate=*/true);
    ARCHZKP_CHECK(t1_probe.m_rows == plan.jagged_t1.m_rows_packed);

    auto row_merge_slots_for = [](const JointMatrixLayout& lay) noexcept -> uint64_t {
        return (lay.log2_m_rows > 0U) ? (2ULL * static_cast<uint64_t>(lay.log2_m_rows) + 1ULL) : 0ULL;
    };
    const uint64_t pcs_row_merge_slots =
        3ULL +  // tree_sum_slots for trees 0, 1, 2 (non-last trees)
        row_merge_slots_for(plan.tree0_layout) +
        row_merge_slots_for(t1_probe) +
        row_merge_slots_for(plan.tree2_layout) +
        row_merge_slots_for(plan.tree3_layout);

    // Exact deterministic mask-slot budget (2 bridge scalars + 24 ZCs + 10 LogUps + LogUp* + JaggedReduction + PCS Row-Merge)
    uint64_t mask_slots = 2ULL;  // s_logit_bridge, s_attn_diag
    for (const auto& zm : plan.zc_metas) mask_slots += zc_mask_slots(zm);
    for (const auto& lm : plan.logup_metas) mask_slots += logup_mask_slots(lm);
    mask_slots += logup_mask_slots(plan.lu_fn_meta);
    mask_slots += zc_mask_slots({ZeroCheckMode::SUM, plan.lu_fn_meta.table_log2_size, 2U, 2U, 1U});
    mask_slots += JaggedReductionProof::required_mask_slots(plan.jagged_t1.log2_dense_domain);
    mask_slots += pcs_row_merge_slots;
    plan.required_mask_slots = mask_slots;

    plan.tree1_layout = JointMatrixLayout::build(
        /*tree_id=*/1U, /*is_ext=*/false, t1_block_regs, t1_k_data, b_tail_onl,
        regime, /*attach_periodic_mask=*/true, plan.required_mask_slots,
        /*has_static_ood_anchor=*/false, /*use_online_rate=*/true);
    ARCHZKP_CHECK(plan.tree1_layout.m_rows == plan.jagged_t1.m_rows_packed);
    ARCHZKP_CHECK(plan.tree1_layout.log2_m_rows == t1_probe.log2_m_rows);
    ARCHZKP_CHECK(plan.required_mask_slots <= plan.tree1_layout.max_usable_mask_slots(regime));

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
    bytes += LogUpStarProof::exact_wire_bytes(plan.lu_fn_meta.query_log2_sizes, plan.lu_fn_meta.table_log2_size);
    bytes += JaggedReductionProof::exact_wire_bytes(plan.jagged_t1.log2_dense_domain);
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
    lu_fn_proof.serialize(w);
    tree1_jagged_proof.serialize(w);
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

    prf.lu_fn_proof = LogUpStarProof::deserialize(
        r, plan.lu_fn_meta.query_log2_sizes, plan.lu_fn_meta.table_log2_size);
    prf.tree1_jagged_proof = JaggedReductionProof::deserialize(r, plan.jagged_t1.log2_dense_domain);

    const std::array<JointMatrixLayout, 4> layouts = {
        plan.tree0_layout, plan.tree1_layout, plan.tree2_layout, plan.tree3_layout,
    };
    prf.pcs_proof = BatSigmaPcsProof::deserialize(r, layouts, regime);
    return prf;
}

JointMatrixLayout build_batch_bridge_layout(uint32_t batch_size, const RegimeParams& regime) {
    const uint32_t max_batch = max_batch_infer_size_for_regime(regime);
    if (batch_size == 0U || batch_size > max_batch) {
        throw std::invalid_argument(
            "build_batch_bridge_layout: batch_size must be in [1, " + std::to_string(max_batch) + "]");
    }
    const uint64_t k_bridge_data = std::max<uint64_t>(64ULL, next_pow2_u64(static_cast<uint64_t>(batch_size)));
    const std::array<TableRegistration, 1> regs = {
        TableRegistration::make("bridge_mask", {static_cast<uint32_t>(k_bridge_data)}),
    };
    const bool use_static_ood = (regime.num_ood_samples > 0U);
    const uint64_t b_tail =
        (static_cast<uint64_t>(batch_size) + 1ULL) *
            static_cast<uint64_t>(regime.per_opening_blinding_slots_for(/*is_online=*/true)) +
        (use_static_ood ? (3ULL * static_cast<uint64_t>(regime.num_ood_samples)) : 0ULL);
    return JointMatrixLayout::build(
        /*tree_id=*/4U,
        /*is_ext=*/true,
        regs,
        /*target_k_data=*/k_bridge_data,
        b_tail,
        regime,
        /*attach_periodic_mask=*/false,
        /*min_mask_slots=*/0ULL,
        /*has_static_ood_anchor=*/use_static_ood,
        /*use_online_rate=*/true);
}

JointMatrixLayout build_batch_stage_b_mask_layout(const RegimeParams& regime) {
    const std::array<TableRegistration, 1> regs = {
        TableRegistration::make("batch_sb/zero_anchor", {1U}),
    };
    return JointMatrixLayout::build(
        /*tree_id=*/5U,
        /*is_ext=*/false,
        regs,
        /*target_k_data=*/1ULL,
        /*b_tail=*/static_cast<uint64_t>(regime.per_opening_blinding_slots_for(/*is_online=*/true)),
        regime,
        /*attach_periodic_mask=*/true,
        /*min_mask_slots=*/256ULL,
        /*has_static_ood_anchor=*/false,
        /*use_online_rate=*/true);
}

size_t BatchStageAProof::exact_wire_bytes(const TierConfig& tier,
                                          const TokenizerDims& tok_dims,
                                          const SessionDims& sdims,
                                          uint64_t replica_max_openings,
                                          const JointMatrixLayout& bridge_layout,
                                          const RegimeParams& regime) {
    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_max_openings, regime);
    size_t bytes = 3ULL * 32ULL + 2ULL * 24ULL;  // 3 Merkle roots + 2 masked bridge scalars
    for (const auto& zm : plan.zc_metas) {
        bytes += ZeroCheckProof::exact_wire_bytes(zm.num_vars, zm.degree, zm.priv_degree, zm.num_end_values);
    }
    for (const auto& lm : plan.logup_metas) {
        bytes += LogUpGkrProof::exact_wire_bytes(lm.query_log2_sizes, lm.table_log2_size);
    }
    bytes += LogUpStarProof::exact_wire_bytes(plan.lu_fn_meta.query_log2_sizes, plan.lu_fn_meta.table_log2_size);
    bytes += JaggedReductionProof::exact_wire_bytes(plan.jagged_t1.log2_dense_domain);
    bytes += 24ULL;  // shown_0
    const std::array<JointMatrixLayout, 4> online_layouts = {
        plan.tree1_layout, plan.tree2_layout, plan.tree3_layout, bridge_layout,
    };
    bytes += BatSigmaPcsProof::exact_wire_bytes(online_layouts, regime);
    return bytes;
}

void BatchStageAProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(zc_proofs.size() == NUM_ONLINE_ZEROCHECKS);
    ARCHZKP_CHECK(logup_proofs.size() == NUM_ONLINE_LOGUPS);

    write_digest(w, tree1_root);
    write_digest(w, tree2_root);
    write_digest(w, tree3_root);
    write_ext_le(w, s_logit_bridge_shown);
    write_ext_le(w, s_attn_diag_shown);
    for (const auto& zp : zc_proofs) zp.serialize(w);
    for (const auto& lp : logup_proofs) lp.serialize(w);
    lu_fn_proof.serialize(w);
    tree1_jagged_proof.serialize(w);
    write_ext_le(w, shown_0);
    online_pcs_proof.serialize(w);
}

BatchStageAProof BatchStageAProof::deserialize(BinaryReader& r,
                                               const TierConfig& tier,
                                               const TokenizerDims& tok_dims,
                                               const SessionDims& sdims,
                                               uint64_t replica_max_openings,
                                               const JointMatrixLayout& bridge_layout,
                                               const RegimeParams& regime) {
    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_max_openings, regime);
    BatchStageAProof prf;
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

    prf.lu_fn_proof = LogUpStarProof::deserialize(
        r, plan.lu_fn_meta.query_log2_sizes, plan.lu_fn_meta.table_log2_size);
    prf.tree1_jagged_proof = JaggedReductionProof::deserialize(r, plan.jagged_t1.log2_dense_domain);
    prf.shown_0 = read_ext_canonical(r);

    const std::array<JointMatrixLayout, 4> online_layouts = {
        plan.tree1_layout, plan.tree2_layout, plan.tree3_layout, bridge_layout,
    };
    prf.online_pcs_proof = BatSigmaPcsProof::deserialize(r, online_layouts, regime);
    return prf;
}

}  // namespace archzkp

namespace archzkp {
namespace {

static bool archzkp_profile_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("ARCHZKP_PROFILE");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

struct PoolsProfile {
    double residency_ms = 0.0;
    double tree1_pack_ms = 0.0;
    double tree1_mult_ms = 0.0;
    double tree1_commit_ms = 0.0;
    bool tree1_gpu_compact = false;
    double pre_t2_zc_ms = 0.0;
    double auth_fold_w_ms = 0.0;
    double auth_fold_x_and_other_ms = 0.0;
    double af_x_logit_ms = 0.0;
    double af_acc_lin_ms = 0.0;
    double af_x_bar_ms = 0.0;
    double af_gather_pmm_ms = 0.0;
    double af_bus_wiring_ms = 0.0;
    double af_other_ms = 0.0;
    double af_claims_ms = 0.0;
    double logup_star_push_ms = 0.0;
    double tree2_commit_ms = 0.0;
    double tree3_fold_ms = 0.0;
    double tree3_commit_only_ms = 0.0;
    double tree3_commit_ms = 0.0;
    double bus_release_ms = 0.0;
    double zerocheck_ms = 0.0;
    double logup_gkr_ms = 0.0;
    double logup_star_prove_ms = 0.0;
    double jagged_ms = 0.0;
    double static_eval_ms = 0.0;
    double pcs_open_ms = 0.0;
    std::array<double, NUM_ONLINE_ZEROCHECKS> zc_each_ms{};
    std::array<double, NUM_ONLINE_LOGUPS> lu_each_ms{};
};

thread_local PoolsProfile* g_active_pools_profile = nullptr;

struct ScopedActivePoolsProfile {
    PoolsProfile* prev = nullptr;
    explicit ScopedActivePoolsProfile(PoolsProfile* p) noexcept : prev(g_active_pools_profile) {
        g_active_pools_profile = p;
    }
    ~ScopedActivePoolsProfile() noexcept {
        g_active_pools_profile = prev;
    }
};

void print_pools_profile(const char* mode,
                         const std::string& tier_id,
                         uint32_t T,
                         int batch_idx,
                         const PoolsProfile& p,
                         double total_ms) {
    const double logup_star_total = p.logup_star_push_ms + p.logup_star_prove_ms;
    std::fprintf(stderr,
                 "[ARCHZKP_PROFILE] pools mode=%s tier=%s T=%u batch_idx=%d "
                 "tree1_pack=%.3f tree1_mult=%.3f (gpu_compact=%d) tree1_commit=%.3f "
                 "auth_fold_w=%.3f auth_fold_x_and_other=%.3f tree2_commit=%.3f "
                 "zerocheck=%.3f logup_gkr=%.3f logup_star=%.3f jagged=%.3f "
                 "tree3_commit=%.3f static_eval=%.3f pcs_open=%.3f total_pools_ms=%.3f\n",
                 mode, tier_id.c_str(), T, batch_idx,
                 p.tree1_pack_ms, p.tree1_mult_ms, p.tree1_gpu_compact ? 1 : 0, p.tree1_commit_ms,
                 p.auth_fold_w_ms, p.auth_fold_x_and_other_ms, p.tree2_commit_ms,
                 p.zerocheck_ms, p.logup_gkr_ms, logup_star_total, p.jagged_ms,
                 p.tree3_commit_ms, p.static_eval_ms, p.pcs_open_ms, total_ms);
    std::fprintf(stderr,
                 "[ARCHZKP_PROFILE] pools_detail af_x_logit=%.3f af_acc_lin=%.3f af_x_bar=%.3f "
                 "af_gather_pmm=%.3f af_bus_wiring=%.3f af_other=%.3f af_claims=%.3f "
                 "logup_star_push=%.3f logup_star_prove=%.3f tree3_fold=%.3f tree3_commit_only=%.3f "
                 "residency=%.3f bus_release=%.3f pre_t2_zc=%.3f\n",
                 p.af_x_logit_ms, p.af_acc_lin_ms, p.af_x_bar_ms,
                 p.af_gather_pmm_ms, p.af_bus_wiring_ms, p.af_other_ms, p.af_claims_ms,
                 p.logup_star_push_ms, p.logup_star_prove_ms, p.tree3_fold_ms, p.tree3_commit_only_ms,
                 p.residency_ms, p.bus_release_ms, p.pre_t2_zc_ms);
    std::fprintf(stderr, "[ARCHZKP_PROFILE] pools_iop zc_ms=[");
    bool first = true;
    for (size_t i = 0; i < NUM_ONLINE_ZEROCHECKS; ++i) {
        if (p.zc_each_ms[i] >= 1.0) {
            std::fprintf(stderr, "%sZC[%zu]=%.2f", first ? "" : " ", i, p.zc_each_ms[i]);
            first = false;
        }
    }
    std::fprintf(stderr, "] lu_ms=[");
    first = true;
    for (size_t i = 0; i < NUM_ONLINE_LOGUPS; ++i) {
        if (p.lu_each_ms[i] >= 1.0 || i == NUM_ONLINE_LOGUPS - 1U) {
            std::fprintf(stderr, "%sLU[%zu]=%.2f", first ? "" : " ", i, p.lu_each_ms[i]);
            first = false;
        }
    }
    std::fprintf(stderr, "]\n");
}

template <typename Cell>
void fill_tree1_multiplicity_spans(const StaticModelBundle& model,
                                   const BatchWitnessBus& bus,
                                   const std::array<std::span<Cell>, 6>& counts,
                                   Cell one) {
    PoolsProfile* prof = g_active_pools_profile;
    std::chrono::steady_clock::time_point t0{};
    if (prof != nullptr) t0 = std::chrono::steady_clock::now();
    const auto& tier = model.tier;
    const uint32_t T = bus.T, D = tier.D;
    const auto [m_emb, m_srcx, m_wid, m_slot, m_ngrp, m_bread] = counts;
    for (uint32_t u = 0; u < tier.B_emb_max; ++u) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t we = bus.wid_emb[static_cast<size_t>(u) * T + t];
            const uint32_t rt = bus.r_tok[t];
            m_emb[static_cast<size_t>(we) * D + rt] += one;
        }
    }
    for (uint32_t i = 0; i < tier.I_mm; ++i) {
        m_srcx[model.src_X[i]] += one;
        m_wid[model.wid[i]] += one;
        m_slot[model.acc_slot[i]] += one;
    }
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        m_ngrp[model.grp_id[u]] += one;
    }
    for (uint32_t u = 0; u < tier.N_lin; ++u) m_bread[model.src_res[u]] += one;
    for (uint32_t u = 0; u < tier.B_norm; ++u) m_bread[model.src_norm[u]] += one;
    for (uint32_t u = 0; u < tier.B_rope; ++u) m_bread[model.src_rope[u]] += one;
    for (uint32_t u = 0; u < tier.B_swiglu; ++u) {
        m_bread[model.src_gate[u]] += one;
        m_bread[model.src_up[u]] += one;
    }
    for (uint32_t h = 0; h < tier.B_attn; ++h) {
        m_bread[model.src_Q[h]] += one;
        m_bread[model.src_K[h]] += one;
        m_bread[model.src_V[h]] += one;
    }
    if (prof != nullptr) {
        prof->tree1_mult_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

}  // namespace

#if defined(ARCHZKP_CUDA_ENABLED)
namespace detail {
void fill_tree1_multiplicities(const StaticModelBundle&, const BatchWitnessBus&,
                               const std::array<std::span<uint32_t>, 6>&);
}
void detail::fill_tree1_multiplicities(const StaticModelBundle& model,
                                       const BatchWitnessBus& bus,
                                       const std::array<std::span<uint32_t>, 6>& counts) {
    fill_tree1_multiplicity_spans(model, bus, counts, uint32_t{1});
}
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
void cuda_auth_fold_dev_i32_bc(const int32_t* src, uint32_t A, uint32_t B, uint32_t C,
                               std::span<const ExtField> eq_b, std::span<const ExtField> eq_c,
                               std::span<ExtField> out,
                               std::span<const uint32_t> active_ids = {});
void cuda_auth_fold_x_bar_dev_i32_b(const int32_t* x, uint32_t S_cap, uint32_t T, uint32_t D,
                                   std::span<const ExtField> eq_t, std::span<ExtField> out,
                                   GpuLinBarCache* cache,
                                   std::span<const uint32_t> active_ids = {});
bool cuda_auth_fold_x_logit_t_dev_i32(const int32_t* x, uint32_t B_V, uint32_t T, uint32_t D, uint32_t V_tok,
                                     std::span<const ExtField> eq_bv, std::span<const ExtField> eq_lc,
                                     std::span<ExtField> out);
bool cuda_logup_star_accumulate_compact_pushforward(
    std::span<const GpuLogUpStarPushInput>, std::span<const CompactFpRange>,
    std::span<const CompactFpRange>, std::span<ExtField>);
}
#endif

namespace {

struct PoolsDescCacheKey {
    Digest256 static_root{};
    Digest256 struct_digest{};
    uint32_t T = 0U;
    bool operator==(const PoolsDescCacheKey&) const noexcept = default;
};

void build_slot_runs(std::span<const uint32_t> flags,
                     std::vector<uint32_t>& active_ids,
                     std::vector<detail::PoolsSlotRun>& active_runs,
                     std::vector<detail::PoolsSlotRun>* idle_runs_opt,
                     uint32_t* num_idle_opt = nullptr) {
    active_ids.clear();
    active_runs.clear();
    if (idle_runs_opt != nullptr) idle_runs_opt->clear();
    const uint32_t n = static_cast<uint32_t>(flags.size());
    uint32_t idle_cnt = 0U;
    uint32_t i = 0U;
    while (i < n) {
        const bool act = (flags[i] != 0U);
        const uint32_t start = i;
        while (i < n && ((flags[i] != 0U) == act)) {
            if (act) active_ids.push_back(i);
            ++i;
        }
        const uint32_t cnt = i - start;
        if (act) {
            active_runs.push_back({start, cnt});
        } else {
            idle_cnt += cnt;
            if (idle_runs_opt != nullptr) {
                idle_runs_opt->push_back({start, cnt});
            }
        }
    }
    if (num_idle_opt != nullptr) *num_idle_opt = idle_cnt;
}

void hash_u32_vec(Blake3State& st, const std::vector<uint32_t>& v) {
    const uint64_t sz = static_cast<uint64_t>(v.size());
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&sz), sizeof(sz)));
    if (!v.empty()) {
        st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),
                                           v.size() * sizeof(uint32_t)));
    }
}

Digest256 compute_pools_struct_digest(const StaticModelBundle& m,
                                      uint32_t T,
                                      const Digest256* static_root_opt) {
    Blake3State st;
    st.init();
    const auto& t = m.tier;
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(t.tier_id.data()), t.tier_id.size()));
    const std::array<uint32_t, 13> hdr = {
        t.S_cap, t.D, t.R_cap, t.I_mm, t.N_lin, t.B_norm, t.G_norm,
        t.B_swiglu, t.B_rope, t.B_attn, t.B_emb_max, t.T_max, T,
    };
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(hdr.data()), sizeof(hdr)));
    st.update(std::span<const uint8_t>(m.tokenizer_digest.data(), m.tokenizer_digest.size()));
    if (static_root_opt != nullptr) {
        st.update(std::span<const uint8_t>(static_root_opt->data(), static_root_opt->size()));
    }
    // Always mix compact active/real flags (< 200 KiB on 8B -> < 0.04 ms) so synthetic mutations never collide.
    hash_u32_vec(st, m.active_drawer);
    hash_u32_vec(st, m.is_real_emb);
    hash_u32_vec(st, m.is_real_lin);
    hash_u32_vec(st, m.is_real_norm);
    hash_u32_vec(st, m.b_grp);
    hash_u32_vec(st, m.is_real_rope);
    hash_u32_vec(st, m.is_real_swiglu);
    hash_u32_vec(st, m.is_real_attn);
    if (static_root_opt == nullptr) {
        // Standalone calls without static_tree root hash full routing tables too.
        hash_u32_vec(st, m.is_real_mm);
        hash_u32_vec(st, m.src_X);
        hash_u32_vec(st, m.acc_slot);
        hash_u32_vec(st, m.wid);
        hash_u32_vec(st, m.src_res);
        hash_u32_vec(st, m.grp_id);
        hash_u32_vec(st, m.src_norm);
        hash_u32_vec(st, m.src_rope);
        hash_u32_vec(st, m.src_gate);
        hash_u32_vec(st, m.src_up);
        hash_u32_vec(st, m.src_Q);
        hash_u32_vec(st, m.src_K);
        hash_u32_vec(st, m.src_V);
    }
    return st.finalize_256();
}

std::vector<uint32_t> scan_host_w_packed_nonzero(std::span<const uint8_t> w_sp,
                                                 uint32_t R_cap,
                                                 uint32_t D) {
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_sp.size() == static_cast<size_t>(R_cap) * block_bytes);
    std::vector<uint8_t> flags(R_cap, 0U);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 256) if (R_cap >= 1024U)
#endif
    for (int64_t r_i = 0; r_i < static_cast<int64_t>(R_cap); ++r_i) {
        const uint8_t* p = w_sp.data() + static_cast<size_t>(r_i) * block_bytes;
        size_t off = 0ULL;
        uint8_t nz = 0U;
        for (; off + 8ULL <= block_bytes; off += 8ULL) {
            uint64_t word = 0ULL;
            std::memcpy(&word, p + off, sizeof(word));
            if (word != 0ULL) {
                nz = 1U;
                break;
            }
        }
        if (nz == 0U) {
            for (; off < block_bytes; ++off) {
                if (p[off] != 0U) {
                    nz = 1U;
                    break;
                }
            }
        }
        flags[static_cast<size_t>(r_i)] = nz;
    }
    std::vector<uint32_t> out;
    out.reserve(R_cap);
    for (uint32_t r = 0U; r < R_cap; ++r) {
        if (flags[r] != 0U) out.push_back(r);
    }
    return out;
}

bool try_scan_nonzero_w_blocks(const StaticModelBundle& model,
                               const JointMasterTree* static_tree_opt,
                               std::vector<uint32_t>& out) {
    const uint32_t R_cap = model.tier.R_cap;
    const uint32_t D = model.tier.D;
    const auto w_sp = model.w_packed_span();
    if (!w_sp.empty()) {
        out = scan_host_w_packed_nonzero(w_sp, R_cap, D);
        return true;
    }
    if (static_tree_opt == nullptr) return false;
    const auto& st_lay = static_tree_opt->layout();
    if (ST_W >= st_lay.tables.size()) return false;
    const size_t w_need = static_cast<size_t>(R_cap) * D * D;
    const size_t st_elems = static_cast<size_t>(st_lay.m_rows) * static_cast<size_t>(st_lay.k_data);
    const auto& e = st_lay.tables[ST_W];
    if (e.num_elems != w_need || (e.col_start != 0ULL && e.num_rows != 1ULL)) return false;
    const size_t w_off = static_cast<size_t>(e.row_start) * static_cast<size_t>(st_lay.k_data) +
                         static_cast<size_t>(e.col_start);
    if (w_off > st_elems || w_need > st_elems - w_off) return false;
    if (const auto* compact = static_tree_opt->compact_source()) {
        auto read = compact->lock_device_segments_in_range(w_off, w_need);
        const auto segs = read.segments();
        if (segs.size() == 1U && w_off >= segs.front().offset) {
            const auto& seg = segs.front();
            const size_t off = w_off - seg.offset;
            if (off <= seg.count && w_need <= seg.count - off &&
                seg.codec == CompactFpRowSource::Codec::PACKED_INT20_SIGNED) {
#if defined(ARCHZKP_CUDA_ENABLED)
                if (seg.device_bytes != nullptr && is_cuda_available()) {
                    read.mark_cuda_work();
                    const auto* d_w = static_cast<const uint8_t*>(seg.device_bytes) + off * 3ULL;
                    if (cuda::cuda_scan_nonzero_w_blocks_dev(d_w, R_cap, D, out)) {
                        return true;
                    }
                }
#endif
                if (!seg.bytes.empty()) {
                    out = scan_host_w_packed_nonzero(seg.bytes.subspan(off * 3ULL, w_need * 3ULL), R_cap, D);
                    return true;
                }
            }
        }
    }
    const auto w_fp = static_tree_opt->try_dense_fp_range(w_off, w_need);
    if (!w_fp.empty()) {
        const size_t blk = static_cast<size_t>(D) * D;
        std::vector<uint8_t> flags(R_cap, 0U);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 256) if (R_cap >= 1024U)
#endif
        for (int64_t r_i = 0; r_i < static_cast<int64_t>(R_cap); ++r_i) {
            const Fp* p = w_fp.data() + static_cast<size_t>(r_i) * blk;
            uint8_t nz = 0U;
            for (size_t i = 0; i < blk; ++i) {
                if (p[i].v != 0ULL) {
                    nz = 1U;
                    break;
                }
            }
            flags[static_cast<size_t>(r_i)] = nz;
        }
        out.clear();
        out.reserve(R_cap);
        for (uint32_t r = 0U; r < R_cap; ++r) {
            if (flags[r] != 0U) out.push_back(r);
        }
        return true;
    }
    return false;
}

std::shared_ptr<detail::PoolsModelDescriptors> build_pools_model_descriptors(
    const StaticModelBundle& model,
    uint32_t T,
    const JointMasterTree* static_tree_opt,
    bool scan_weights) {
    auto desc = std::make_shared<detail::PoolsModelDescriptors>();
    desc->T = T;
    const auto& tier = model.tier;
    const uint64_t D = tier.D;
    const uint64_t td = static_cast<uint64_t>(T) * D;
    const uint64_t tdh = static_cast<uint64_t>(T) * (D / 2ULL);
    const uint64_t Th = static_cast<uint64_t>(T) / 2ULL;
    const uint64_t tri = Th * static_cast<uint64_t>(T);

    build_slot_runs(model.active_drawer, desc->active_drawer_ids, desc->active_drawer_runs, nullptr);
    build_slot_runs(model.is_real_emb, desc->active_emb_ids, desc->active_emb_runs, nullptr);
    build_slot_runs(model.is_real_lin, desc->active_lin_ids, desc->active_lin_runs,
                    &desc->idle_lin_runs, &desc->num_idle_lin);
    build_slot_runs(model.is_real_norm, desc->active_norm_ids, desc->active_norm_runs,
                    &desc->idle_norm_runs, &desc->num_idle_norm);
    {
        std::vector<detail::PoolsSlotRun> grp_runs_unused;
        build_slot_runs(model.b_grp, desc->active_grp_ids, grp_runs_unused, nullptr);
    }
    build_slot_runs(model.is_real_rope, desc->active_rope_ids, desc->active_rope_runs,
                    &desc->idle_rope_runs, &desc->num_idle_rope);
    build_slot_runs(model.is_real_swiglu, desc->active_swiglu_ids, desc->active_swiglu_runs,
                    &desc->idle_swiglu_runs, &desc->num_idle_swiglu);
    build_slot_runs(model.is_real_attn, desc->active_attn_ids, desc->active_attn_runs,
                    &desc->idle_attn_runs, &desc->num_idle_attn);
    desc->active_mm_ids.reserve(tier.I_mm);
    for (uint32_t i = 0U; i < tier.I_mm; ++i) {
        if (model.is_real_mm[i] != 0U) desc->active_mm_ids.push_back(i);
    }

    // Precompute static multiplicity columns (5 of 6 host multiplicity tables are 100% static per model!)
    desc->base_m_lin_src_x.assign(tier.S_cap, 0U);
    desc->base_m_lin_wid.assign(tier.R_cap, 0U);
    desc->base_m_lin_slot.assign(tier.N_lin, 0U);
    desc->base_m_norm_grp.assign(tier.G_norm, 0U);
    desc->base_m_bus_reads.assign(tier.S_cap, 0U);
    desc->first_op.assign(tier.R_cap, tier.I_mm);
    for (uint32_t i = 0U; i < tier.I_mm; ++i) {
        desc->base_m_lin_src_x[model.src_X[i]] += 1U;
        const uint32_t w = model.wid[i];
        desc->base_m_lin_wid[w] += 1U;
        if (desc->first_op[w] == tier.I_mm) desc->first_op[w] = i;
        desc->base_m_lin_slot[model.acc_slot[i]] += 1U;
    }
    for (uint32_t u = 0U; u < tier.B_norm; ++u) desc->base_m_norm_grp[model.grp_id[u]] += 1U;
    for (uint32_t u = 0U; u < tier.N_lin; ++u) desc->base_m_bus_reads[model.src_res[u]] += 1U;
    for (uint32_t u = 0U; u < tier.B_norm; ++u) desc->base_m_bus_reads[model.src_norm[u]] += 1U;
    for (uint32_t u = 0U; u < tier.B_rope; ++u) desc->base_m_bus_reads[model.src_rope[u]] += 1U;
    for (uint32_t u = 0U; u < tier.B_swiglu; ++u) {
        desc->base_m_bus_reads[model.src_gate[u]] += 1U;
        desc->base_m_bus_reads[model.src_up[u]] += 1U;
    }
    for (uint32_t h = 0U; h < tier.B_attn; ++h) {
        desc->base_m_bus_reads[model.src_Q[h]] += 1U;
        desc->base_m_bus_reads[model.src_K[h]] += 1U;
        desc->base_m_bus_reads[model.src_V[h]] += 1U;
    }

    // Precompute exact idle-slot histogram base counts over [U16(65536), U12(4096), U8(256)]
    desc->idle_hist_base_counts.assign(detail::PoolsModelDescriptors::kHistBins, 0ULL);
    uint64_t* const h16 = desc->idle_hist_base_counts.data();
    uint64_t* const h12 = h16 + T_U16_SIZE;
    uint64_t* const h8  = h12 + T_U12_SIZE;
    uint64_t c16 = 0ULL, c12 = 0ULL, c8 = 0ULL;

    // 1. Linear idle slots (7 U16, 1 U12, 2 U8)
    if (desc->num_idle_lin != 0U) {
        const uint64_t n = static_cast<uint64_t>(desc->num_idle_lin) * td;
        h16[0U] += 7ULL * n;    c16 += 7ULL * n;
        h12[2048U] += 1ULL * n; c12 += 1ULL * n;
        h8[128U] += 2ULL * n;   c8  += 2ULL * n;
    }
    // 2. RMSNorm 3D idle slots (7 U16, 2 U12, 2 U8)
    if (desc->num_idle_norm != 0U) {
        const uint64_t n = static_cast<uint64_t>(desc->num_idle_norm) * td;
        h16[0U] += 7ULL * n;    c16 += 7ULL * n;
        h12[2048U] += 2ULL * n; c12 += 2ULL * n;
        h8[128U] += 2ULL * n;   c8  += 2ULL * n;
    }
    // 3. RoPE idle slots (1 full + 9 half U16, 4 half U12, 1 full + 1 half U8)
    if (desc->num_idle_rope != 0U) {
        const uint64_t nf = static_cast<uint64_t>(desc->num_idle_rope) * td;
        const uint64_t nh = static_cast<uint64_t>(desc->num_idle_rope) * tdh;
        h16[0U] += nf + 9ULL * nh; c16 += nf + 9ULL * nh;
        h12[2048U] += 4ULL * nh;   c12 += 4ULL * nh;
        h8[128U] += nf;            c8  += nf;
        h8[0U] += nh;              c8  += nh;
    }
    // 4. SwiGLU idle slots (6 U16, 1 U12, 2 U8)
    if (desc->num_idle_swiglu != 0U) {
        const uint64_t n = static_cast<uint64_t>(desc->num_idle_swiglu) * td;
        h16[0U] += 6ULL * n;    c16 += 6ULL * n;
        h12[2048U] += 1ULL * n; c12 += 1ULL * n;
        h8[128U] += 1ULL * n;   c8  += 1ULL * n;
        h8[0U] += 1ULL * n;     c8  += 1ULL * n;
    }
    // 5. AttentionPool idle heads (3D + Tri + Diag + Row)
    if (desc->num_idle_attn != 0U) {
        const auto& luts = PublicLuts::instance();
        const uint64_t raw_exp_0 = static_cast<uint64_t>(luts.lookup_exp18(0));
        ARCHZKP_CHECK(raw_exp_0 >= 1ULL);
        const uint64_t rg0 = raw_exp_0 - 1ULL;
        const uint64_t nh_attn = static_cast<uint64_t>(desc->num_idle_attn);

        // 5a. 3D (8 U16, 1 U12, 4 U8)
        const uint64_t n3 = nh_attn * td;
        h16[0U] += 4ULL * n3;
        h16[raw_exp_0 & 0xFFFFULL] += n3;
        h16[(raw_exp_0 >> 16U) & 0xFFFFULL] += n3;
        h16[rg0 & 0xFFFFULL] += n3;
        h16[(rg0 >> 16U) & 0xFFFFULL] += n3;
        c16 += 8ULL * n3;
        h12[2048U] += n3;
        c12 += n3;
        h8[128U] += 2ULL * n3;
        h8[(raw_exp_0 >> 32U) & 0xFFULL] += n3;
        h8[(rg0 >> 32U) & 0xFFULL] += n3;
        c8 += 4ULL * n3;

        // 5b. Tri (9 U16, 1 U12, 2 U8)
        const uint64_t ntri = nh_attn * tri;
        h16[0U] += 7ULL * ntri;
        h16[32768U] += ntri;
        h12[2048U] += ntri;
        c12 += ntri;
        h8[0U] += ntri;
        // Exact DOUT_L0 (U16) & DOUT_L1 (U8) distribution over (a in [0, Th), b in [0, T))
        uint64_t dout_check = Th;
        h16[0U] += nh_attn * Th;
        h8[0U] += nh_attn * Th;
        for (uint64_t dist = 1ULL; dist < static_cast<uint64_t>(T); ++dist) {
            const uint64_t cnt_pos = std::min<uint64_t>(Th, static_cast<uint64_t>(T) - dist);
            const uint64_t cnt_neg = (Th > dist) ? (Th - dist) : 0ULL;
            const uint64_t cnt = cnt_pos + cnt_neg;
            dout_check += cnt;
            const uint64_t d_out = dist - 1ULL;
            h16[d_out & 0xFFFFULL] += nh_attn * cnt;
            h8[(d_out >> 16U) & 0xFFULL] += nh_attn * cnt;
        }
        ARCHZKP_CHECK(dout_check == tri);
        c16 += 9ULL * ntri;
        c8  += 2ULL * ntri;

        // 5c. Diag (7 U16, 1 U12)
        const uint64_t ndiag = nh_attn * Th;
        h16[0U] += 6ULL * ndiag;
        h16[32768U] += ndiag;
        c16 += 7ULL * ndiag;
        h12[2048U] += ndiag;
        c12 += ndiag;

        // 5d. Row (1 U16, 1 U8)
        const uint64_t nrow = nh_attn * static_cast<uint64_t>(T);
        h16[0U] += nrow; c16 += nrow;
        h8[0U]  += nrow; c8  += nrow;
    }
    desc->idle_range_cells = {c16, c12, c8};

    desc->has_nonzero_w_blocks =
        scan_weights && try_scan_nonzero_w_blocks(model, static_tree_opt, desc->nonzero_w_block_ids);
    return desc;
}

struct PoolsDescCache {
    static constexpr size_t kMaxEntries = 32U;
    std::mutex mu;
    std::vector<std::pair<PoolsDescCacheKey, std::shared_ptr<const detail::PoolsModelDescriptors>>> entries;

    static PoolsDescCache& instance() {
        static PoolsDescCache c;
        return c;
    }
};

}  // namespace

std::shared_ptr<const detail::PoolsModelDescriptors> detail::get_or_build_pools_model_descriptors(
    const StaticModelBundle& model,
    uint32_t T,
    const Digest256* static_root_opt,
    const JointMasterTree* static_tree_opt) {
    PoolsDescCacheKey key;
    if (static_root_opt != nullptr) key.static_root = *static_root_opt;
    key.struct_digest = compute_pools_struct_digest(model, T, static_root_opt);
    key.T = T;

    const bool scan_weights = (static_root_opt != nullptr);
    auto& cache = PoolsDescCache::instance();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const auto& [k, v] : cache.entries) {
            if (k == key) {
                if (v->has_nonzero_w_blocks || !scan_weights ||
                    (static_tree_opt == nullptr && model.w_packed_empty())) {
                    return v;
                }
                break;
            }
        }
    }

    auto built = build_pools_model_descriptors(model, T, static_tree_opt, scan_weights);
    std::lock_guard<std::mutex> lk(cache.mu);
    for (auto& [k, v] : cache.entries) {
        if (k == key) {
            if (!v->has_nonzero_w_blocks && built->has_nonzero_w_blocks) {
                v = built;
            }
            return v;
        }
    }
    if (cache.entries.size() >= PoolsDescCache::kMaxEntries) {
        cache.entries.erase(cache.entries.begin());
    }
    cache.entries.emplace_back(key, built);
    return built;
}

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
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::GpuTree1FnPlanes fn_planes;
#endif
};

Tree1BuildOutput build_and_commit_tree1(const StaticModelBundle& model,
                                        const TokenizerSpec& tok,
                                        const BatchWitnessBus& bus,
                                        const std::vector<uint32_t>& prompt,
                                        const std::vector<uint32_t>& response,
                                        const OnlinePoolPlan& plan,
                                        const Seed256& online_prf_seed,
                                        bool prefer_cuda,
                                        BatchWitnessBus* disposable_bus_opt,
                                        [[maybe_unused]] size_t tree1_device_budget,
                                        [[maybe_unused]] size_t tree1_merkle_reserve,
                                        const detail::PoolsModelDescriptors* desc_opt = nullptr,
                                        PoolsProfile* prof = nullptr) {
    ARCHZKP_CHECK(bus.has_aux_tables);
    const bool tight_ram = host_memory_tight_for_trim(bus.T);
    auto trim_disposable_thp = [&]() noexcept {
#if defined(__linux__)
        if (disposable_bus_opt != nullptr && tight_ram) {
            detail::HugepageExtentPool::instance().trim_free_extents();
        }
#endif
    };
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->Q_lin);
        release_vec(disposable_bus_opt->b_out);
        release_vec(disposable_bus_opt->m_keep);
        trim_disposable_thp();
    }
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

    auto release_attn_inputs = [&] {
        if (disposable_bus_opt != nullptr) {
            release_vec(disposable_bus_opt->wid_emb);
            release_vec(disposable_bus_opt->M_win);
            release_vec(disposable_bus_opt->d_in);
            release_vec(disposable_bus_opt->d_out);
            release_vec(disposable_bus_opt->S_qk);
            release_vec(disposable_bus_opt->r_qk);
            release_vec(disposable_bus_opt->j_peak);
            release_vec(disposable_bus_opt->u_diff);
            release_vec(disposable_bus_opt->b_big);
            release_vec(disposable_bus_opt->u_idx);
            release_vec(disposable_bus_opt->d_big);
            release_vec(disposable_bus_opt->E_attn);
            release_vec(disposable_bus_opt->Z_attn);
            release_vec(disposable_bus_opt->rem_attn);
            trim_disposable_thp();
            if (tight_ram) trim_host_heap();
        }
    };

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        std::shared_ptr<const CompactFpRowSource> compact;
        std::chrono::steady_clock::time_point tp0{};
        const double mult_before = (prof != nullptr) ? prof->tree1_mult_ms : 0.0;
        if (prof != nullptr) tp0 = std::chrono::steady_clock::now();
        if (cuda::cuda_pack_tree1_compact(model, tok, bus, plan, P_len, R_len,
                                         out.z_logit_k_i32, compact, out.fn_planes,
                                         tree1_device_budget, desc_opt)) {
            if (prof != nullptr) {
                const double pack_wall = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp0).count();
                const double mult_delta = prof->tree1_mult_ms - mult_before;
                prof->tree1_gpu_compact = true;
                prof->tree1_pack_ms += std::max(0.0, pack_wall - mult_delta);
            }
            if (disposable_bus_opt != nullptr) {
                release_vec(disposable_bus_opt->Z_logit);
                release_vec(disposable_bus_opt->delta_greedy);
                release_vec(disposable_bus_opt->z_star);
                release_vec(disposable_bus_opt->Z_lin);
                release_vec(disposable_bus_opt->U_eff);
                release_vec(disposable_bus_opt->N_mid);
                release_vec(disposable_bus_opt->sigma_grp);
                release_vec(disposable_bus_opt->h_half);
                release_vec(disposable_bus_opt->b_odd);
                release_vec(disposable_bus_opt->r_inv);
                release_vec(disposable_bus_opt->rem_inv);
                release_vec(disposable_bus_opt->r_slot);
                release_vec(disposable_bus_opt->q_rot);
                release_vec(disposable_bus_opt->phi_rot);
                release_vec(disposable_bus_opt->lo_rot);
                release_vec(disposable_bus_opt->c_rot);
                release_vec(disposable_bus_opt->s_rot);
                release_vec(disposable_bus_opt->S_silu);
            }
            release_attn_inputs();
            std::chrono::steady_clock::time_point tc0{};
            if (prof != nullptr) tc0 = std::chrono::steady_clock::now();
            out.tree1 = JointMasterTree::commit_fp_compact(
                plan.tree1_layout, online_prf_seed, std::move(compact), prefer_cuda, tree1_merkle_reserve);
            if (prof != nullptr) {
                prof->tree1_commit_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
            }
            if (tight_ram) trim_host_heap();
            return out;
        }
    }
#else
    (void)desc_opt;
#endif
    // Allocate 1 contiguous THP-aligned dense Fp buffer for Jagged Tree 1 (m_rows_packed * k_data)
    // without touching all 13-52 GiB twice: parallel witness loops first-touch every packed slice once,
    // and we explicitly zero ONLY the 7 += multiplicity tables, padded greedy tails, and trailing matrix pad!
    trim_host_heap();
    std::chrono::steady_clock::time_point cpu_pack_t0{};
    const double cpu_mult_before = (prof != nullptr) ? prof->tree1_mult_ms : 0.0;
    if (prof != nullptr) cpu_pack_t0 = std::chrono::steady_clock::now();
    {
        uint64_t expected_off = 0ULL;
        for (const auto& sl : plan.jagged_t1.slices) {
            ARCHZKP_CHECK(sl.start_offset == expected_off);
            expected_off += sl.exact_elems;
        }
        ARCHZKP_CHECK(expected_off == plan.jagged_t1.total_packed_elems);
    }
    const size_t t1_total_cells =
        static_cast<size_t>(plan.jagged_t1.m_rows_packed) * static_cast<size_t>(plan.jagged_t1.k_data);
    AlignedFpBuffer dense_fp(t1_total_cells, /*zero_init_parallel=*/false);

    auto tbl_span = [&](uint32_t tid) -> std::span<Fp> {
        const auto& sl = plan.jagged_t1.slices[tid];
        return std::span<Fp>(dense_fp.data() + static_cast<size_t>(sl.start_offset),
                             static_cast<size_t>(sl.exact_elems));
    };
    auto zero_fp_span = [](std::span<Fp> sp) {
        if (sp.empty()) return;
        const size_t bytes = sp.size() * sizeof(Fp);
        auto* dst = reinterpret_cast<uint8_t*>(sp.data());
#if defined(_OPENMP)
        if (bytes >= (1ULL << 20)) {
            constexpr size_t kChunk = 2ULL << 20;
            const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
#pragma omp parallel for schedule(static)
            for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
                const size_t off = static_cast<size_t>(ci) * kChunk;
                const size_t len = std::min(kChunk, bytes - off);
                std::memset(dst + off, 0, len);
            }
            return;
        }
#endif
        std::memset(dst, 0, bytes);
    };
    zero_fp_span(tbl_span(T1_M_EMB));
    zero_fp_span(tbl_span(T1_M_LIN_SRC_X));
    zero_fp_span(tbl_span(T1_M_LIN_WID));
    zero_fp_span(tbl_span(T1_M_LIN_SLOT));
    zero_fp_span(tbl_span(T1_M_NORM_GRP));
    zero_fp_span(tbl_span(T1_M_BUS_READS));
    const size_t packed_end = static_cast<size_t>(plan.jagged_t1.total_packed_elems);
    if (packed_end < t1_total_cells) {
        zero_fp_span(std::span<Fp>(dense_fp.data() + packed_end, t1_total_cells - packed_end));
    }

    fill_tree1_multiplicity_spans(model, bus, std::array{
        tbl_span(T1_M_EMB), tbl_span(T1_M_LIN_SRC_X), tbl_span(T1_M_LIN_WID),
        tbl_span(T1_M_LIN_SLOT), tbl_span(T1_M_NORM_GRP), tbl_span(T1_M_BUS_READS),
    }, Fp::one());

    zero_fp_span(tbl_span(T1_M_ATTN_PEAK));

    // Tree 1 witness packing writes directly into host DDR5 `dense_fp`: multi-core OpenMP runs at full
    // DDR5 bandwidth without unpinned PCIe H2D+D2H round-trips or per-table cudaMalloc overhead.
    constexpr bool use_cuda = false;
    (void)use_cuda;

    auto u16_ptr = [&](U16SliceId sid) -> Fp* {
        const auto& pl = plan.u16_plan.slice(sid);
        return tbl_span(plan.t1_u16_base + pl.chunk_idx).data() + pl.offset;
    };
    auto u12_ptr = [&](U12SliceId sid) -> Fp* {
        const auto& pl = plan.u12_plan.slice(sid);
        return tbl_span(plan.t1_u12_base + pl.chunk_idx).data() + pl.offset;
    };
    auto u8_ptr = [&](U8SliceId sid) -> Fp* {
        const auto& pl = plan.u8_plan.slice(sid);
        return tbl_span(plan.t1_u8_base + pl.chunk_idx).data() + pl.offset;
    };

    auto copy_i32_to_fp = [&](std::span<const int32_t> src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda && src.size() >= (1ULL << 20) && cuda::cuda_convert_i32_to_fp(src, dst)) {
            return;
        }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_signed(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_i64_to_fp = [&](std::span<const int64_t> src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda && src.size() >= (1ULL << 20) && cuda::cuda_convert_i64_to_fp(src, dst)) {
            return;
        }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_signed(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_u32_to_fp = [&](std::span<const uint32_t> src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda && src.size() >= (1ULL << 20) && cuda::cuda_convert_u32_to_fp(src, dst)) {
            return;
        }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_raw_unchecked(src[static_cast<size_t>(i)]);
        }
    };
    auto copy_u64_to_fp = [&](std::span<const uint64_t> src, std::span<Fp> dst) {
        ARCHZKP_CHECK(src.size() == dst.size());
#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda && src.size() >= (1ULL << 20) && cuda::cuda_convert_u64_to_fp(src, dst)) {
            return;
        }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp(src[static_cast<size_t>(i)]);
        }
    };

    // Fused L2-resident thread-local u16/u12/u8 histograms (eliminates 15-45 GiB post-pack DDR5 sweep!)
    std::vector<uint64_t> counts_u16(T_U16_SIZE, 0ULL);
    std::vector<uint64_t> counts_u12(T_U12_SIZE, 0ULL);
    std::vector<uint64_t> counts_u8(256ULL, 0ULL);
    struct ThreadHist {
        std::vector<uint32_t> u16;
        std::vector<uint32_t> u12;
        std::array<uint32_t, 256> u8{};
        uint32_t pending = 0U;
        bool has8 = false;

        ThreadHist(bool need16, bool need12, bool need8) : has8(need8) {
            if (need16) u16.assign(T_U16_SIZE, 0U);
            if (need12) u12.assign(T_U12_SIZE, 0U);
        }
        inline void add16(uint64_t v) noexcept { ++u16[static_cast<size_t>(v)]; }
        inline void add12(uint64_t v) noexcept { ++u12[static_cast<size_t>(v)]; }
        inline void add8(uint64_t v) noexcept { ++u8[static_cast<size_t>(v)]; }
        void flush(std::vector<uint64_t>& g16, std::vector<uint64_t>& g12, std::vector<uint64_t>& g8) noexcept {
#if defined(_OPENMP)
#pragma omp critical(t1_fused_hist_merge)
#endif
            {
                if (!u16.empty()) {
                    for (size_t b = 0; b < T_U16_SIZE; ++b) g16[b] += static_cast<uint64_t>(u16[b]);
                }
                if (!u12.empty()) {
                    for (size_t b = 0; b < T_U12_SIZE; ++b) g12[b] += static_cast<uint64_t>(u12[b]);
                }
                if (has8) {
                    for (size_t b = 0; b < 256ULL; ++b) g8[b] += static_cast<uint64_t>(u8[b]);
                }
            }
            if (!u16.empty()) std::fill(u16.begin(), u16.end(), 0U);
            if (!u12.empty()) std::fill(u12.begin(), u12.end(), 0U);
            if (has8) u8.fill(0U);
            pending = 0U;
        }
    };
    constexpr uint32_t kHistFlushStep = 1U << 26;

    // --- Step 1: Global Bus, EmbedPool & Output-Only K_pad * V_tok Jagged Greedy ---
    copy_i32_to_fp(bus.X, tbl_span(T1_X));
    copy_u32_to_fp(bus.wid_emb, tbl_span(T1_WID_EMB));
    copy_i32_to_fp(bus.Y_emb, tbl_span(T1_Y_EMB));

    const uint32_t V_tok = tok.V_tok;
    out.z_logit_k_i32.assign(static_cast<size_t>(K_pad) * V_tok, 0);
    auto z_logit_sp = tbl_span(T1_Z_LOGIT_K);
    auto z_star_sp = tbl_span(T1_Z_STAR_K);
    const size_t kv_exact_sz = static_cast<size_t>(K_pad) * V_tok;
    auto dg_l0_sp = tbl_span(plan.t1_u16_base + plan.dg_l0_chunk)
                        .subspan(static_cast<size_t>(plan.dg_l0_offset), kv_exact_sz);
    auto dg_l1_sp = tbl_span(plan.t1_u8_base + plan.dg_l1_chunk)
                        .subspan(static_cast<size_t>(plan.dg_l1_offset), kv_exact_sz);
    {
        for (uint32_t k = 0; k < R_len; ++k) {
            const uint32_t t_pos = P_len - 1U + k;
            z_star_sp[k] = Fp::from_signed(bus.z_star[t_pos]);
        }
        if (R_len < K_pad) {
            zero_fp_span(z_star_sp.subspan(R_len));
        }
        const size_t rv_tot = static_cast<size_t>(R_len) * V_tok;
        if (rv_tot < kv_exact_sz) {
            zero_fp_span(z_logit_sp.subspan(rv_tot));
            zero_fp_span(dg_l0_sp.subspan(rv_tot));
            zero_fp_span(dg_l1_sp.subspan(rv_tot));
            counts_u16[0] += (kv_exact_sz - rv_tot);
            counts_u8[0] += (kv_exact_sz - rv_tot);
        }
        std::atomic<int> greedy_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (rv_tot >= 16384ULL)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/false, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(rv_tot); ++idx) {
                const size_t uidx = static_cast<size_t>(idx);
                const uint32_t k = static_cast<uint32_t>(uidx / V_tok);
                const uint32_t v = static_cast<uint32_t>(uidx - static_cast<size_t>(k) * V_tok);
                const size_t src_pos = static_cast<size_t>(P_len - 1U + k) * V_pad + v;
                const int32_t zv = bus.Z_logit[src_pos];
                out.z_logit_k_i32[uidx] = zv;
                z_logit_sp[uidx] = Fp::from_signed(zv);
                const int64_t dg = bus.delta_greedy[src_pos];
                if (dg < 0LL || dg >= (1LL << 24)) {
                    greedy_err.store(1, std::memory_order_relaxed);
                } else {
                    const uint64_t udg = static_cast<uint64_t>(dg);
                    const uint64_t l0 = udg & 0xFFFFULL;
                    const uint64_t l1 = (udg >> 16) & 0xFFULL;
                    dg_l0_sp[uidx] = Fp::from_raw_unchecked(l0);
                    dg_l1_sp[uidx] = Fp::from_raw_unchecked(l1);
                    th.add16(l0);
                    th.add8(l1);
                }
                if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(greedy_err.load(std::memory_order_relaxed) == 0);
    }
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->Z_logit);
        release_vec(disposable_bus_opt->delta_greedy);
        release_vec(disposable_bus_opt->z_star);
        trim_disposable_thp();
    }

    // --- Step 2: LinearPool ---
    {
        const size_t td = static_cast<size_t>(T) * D;
        const size_t n = static_cast<size_t>(tier.N_lin) * td;
        ARCHZKP_CHECK(bus.Acc_lin.size() == n);
        auto res_lin_sp = tbl_span(T1_RES_LIN);
        if (!bus.derive_linear_from_acc_and_x) {
            ARCHZKP_CHECK(bus.Z_lin.size() == n);
            copy_i32_to_fp(bus.Res_lin, res_lin_sp);
        }
        Fp* q_ylo = u16_ptr(U16_LIN_Q_YLO);
        Fp* q_yhi = u8_ptr(U8_LIN_Q_YHI);
        Fp* q_r = u12_ptr(U12_LIN_Q_R);
        Fp* q_s = tbl_span(T1_LIN_Q_S).data();
        Fp* q_d0 = u16_ptr(U16_LIN_Q_D0);
        Fp* q_d1 = u16_ptr(U16_LIN_Q_D1);
        Fp* q_d2 = u16_ptr(U16_LIN_Q_D2);
        Fp* y_lo = u16_ptr(U16_LIN_Y_LO);
        Fp* y_hi = u8_ptr(U8_LIN_Y_HI);
        Fp* y_s = tbl_span(T1_LIN_Y_S).data();
        Fp* y_d0 = u16_ptr(U16_LIN_Y_D0);
        Fp* y_d1 = u16_ptr(U16_LIN_Y_D1);
        Fp* acc_fp = tbl_span(T1_ACC_LIN).data();
        auto pack_linear = [&]<bool Derive>() {
#if defined(_OPENMP)
#pragma omp parallel if (n >= 16384)
#endif
            {
                ThreadHist th(/*need16=*/true, /*need12=*/true, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
                for (uint32_t u = 0; u < tier.N_lin; ++u) {
                    const size_t base = static_cast<size_t>(u) * td;
                    const int32_t* residual = nullptr;
                    const int32_t* bias = nullptr;
                    int64_t res_en = 0;
                    if constexpr (Derive) {
                        residual = bus.X.data() + static_cast<size_t>(model.src_res[u]) * td;
                        bias = model.beta.data() + static_cast<size_t>(u) * D;
                        res_en = static_cast<int64_t>(model.res_en[u]);
                    }
                    for (size_t i = 0; i < td; ++i) {
                        const size_t ui = base + i;
                        const int64_t acc = bus.Acc_lin[ui];
                        acc_fp[ui] = Fp::from_signed(acc);
                        const int64_t q = sat_round_shift12_elem(
                            acc, q_ylo[ui], q_yhi[ui], q_r[ui], q_s[ui], q_d0[ui], q_d1[ui], q_d2[ui]);
                        th.add16(q_ylo[ui].v);
                        th.add8(q_yhi[ui].v);
                        th.add12(q_r[ui].v);
                        th.add16(q_d0[ui].v);
                        th.add16(q_d1[ui].v);
                        th.add16(q_d2[ui].v);

                        int64_t z;
                        if constexpr (Derive) {
                            const int64_t rv = residual[i];
                            res_lin_sp[ui] = Fp::from_signed(rv);
                            z = q + static_cast<int64_t>(bias[i & (D - 1U)]) + res_en * rv;
                        } else {
                            z = bus.Z_lin[ui];
                        }
                        clamp_int24_elem(z, y_lo[ui], y_hi[ui], y_s[ui], y_d0[ui], y_d1[ui]);
                        th.add16(y_lo[ui].v);
                        th.add8(y_hi[ui].v);
                        th.add16(y_d0[ui].v);
                        th.add16(y_d1[ui].v);
                        if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
                    }
                }
                th.flush(counts_u16, counts_u12, counts_u8);
            }
        };
        if (bus.derive_linear_from_acc_and_x) {
            pack_linear.template operator()<true>();
        } else {
            pack_linear.template operator()<false>();
        }
    }
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->Z_lin);
        trim_disposable_thp();
    }

    // --- Step 3A: RMSNorm ---
    copy_i32_to_fp(bus.U_norm, tbl_span(T1_U_NORM));
    copy_i32_to_fp(bus.U_eff, tbl_span(T1_U_EFF));
    copy_u64_to_fp(bus.sigma_part, tbl_span(T1_SIGMA_PART));
    copy_u64_to_fp(bus.r_slot, tbl_span(T1_R_SLOT));
    copy_u64_to_fp(bus.Sigma_grp, tbl_span(T1_SIGMA_GRP));
    copy_u64_to_fp(bus.b_odd, tbl_span(T1_B_ODD));
    copy_u64_to_fp(bus.r_inv, tbl_span(T1_NORM_R_INV));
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
            ThreadHist th(/*need16=*/true, /*need12=*/false, /*need8=*/false);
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
                    norm2_err.store(1, std::memory_order_relaxed);
                    continue;
                }
                const uint64_t sgm = sg - 1ULL;
                const uint64_t rs = Sig - sg * sg;
                const uint64_t gs = 2ULL * sg - rs;
                if (rm >= sg || ri >= kShift32 || rs >= kShift32 || gs >= kShift32) {
                    norm2_err.store(1, std::memory_order_relaxed);
                    continue;
                }
                const uint64_t gi = sg - 1ULL - rm;

                const uint64_t v_sg0 = sg & 0xFFFFULL, v_sg1 = (sg >> 16) & 0xFFFFULL;
                const uint64_t v_sgm0 = sgm & 0xFFFFULL, v_sgm1 = (sgm >> 16) & 0xFFFFULL;
                const uint64_t v_rs0 = rs & 0xFFFFULL, v_rs1 = (rs >> 16) & 0xFFFFULL;
                const uint64_t v_gs0 = gs & 0xFFFFULL, v_gs1 = (gs >> 16) & 0xFFFFULL;
                const uint64_t v_hh0 = hh & 0xFFFFULL, v_hh1 = (hh >> 16) & 0xFFFFULL;
                const uint64_t v_ri0 = ri & 0xFFFFULL, v_ri1 = (ri >> 16) & 0xFFFFULL;
                const uint64_t v_rm0 = rm & 0xFFFFULL, v_rm1 = (rm >> 16) & 0xFFFFULL;
                const uint64_t v_gi0 = gi & 0xFFFFULL, v_gi1 = (gi >> 16) & 0xFFFFULL;

                sg0[i] = Fp::from_raw_unchecked(v_sg0);   sg1[i] = Fp::from_raw_unchecked(v_sg1);
                sgm0[i] = Fp::from_raw_unchecked(v_sgm0); sgm1[i] = Fp::from_raw_unchecked(v_sgm1);
                rs0[i] = Fp::from_raw_unchecked(v_rs0);   rs1[i] = Fp::from_raw_unchecked(v_rs1);
                gs0[i] = Fp::from_raw_unchecked(v_gs0);   gs1[i] = Fp::from_raw_unchecked(v_gs1);
                hh0[i] = Fp::from_raw_unchecked(v_hh0);   hh1[i] = Fp::from_raw_unchecked(v_hh1);
                ri0[i] = Fp::from_raw_unchecked(v_ri0);   ri1[i] = Fp::from_raw_unchecked(v_ri1);
                rm0[i] = Fp::from_raw_unchecked(v_rm0);   rm1[i] = Fp::from_raw_unchecked(v_rm1);
                gi0[i] = Fp::from_raw_unchecked(v_gi0);   gi1[i] = Fp::from_raw_unchecked(v_gi1);

                th.add16(v_sg0);  th.add16(v_sg1);
                th.add16(v_sgm0); th.add16(v_sgm1);
                th.add16(v_rs0);  th.add16(v_rs1);
                th.add16(v_gs0);  th.add16(v_gs1);
                th.add16(v_hh0);  th.add16(v_hh1);
                th.add16(v_ri0);  th.add16(v_ri1);
                th.add16(v_rm0);  th.add16(v_rm1);
                th.add16(v_gi0);  th.add16(v_gi1);
                if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(norm2_err.load(std::memory_order_relaxed) == 0);

        Fp* nm_ylo = u16_ptr(U16_NORM_NM_YLO);
        Fp* nm_yhi = u8_ptr(U8_NORM_NM_YHI);
        Fp* nm_r = u12_ptr(U12_NORM_NM_R);
        Fp* nm_s = tbl_span(T1_NORM_NM_S).data();
        Fp* nm_d0 = u16_ptr(U16_NORM_NM_D0);
        Fp* nm_d1 = u16_ptr(U16_NORM_NM_D1);
        Fp* nm_d2 = u16_ptr(U16_NORM_NM_D2);

        Fp* yn_ylo = u16_ptr(U16_NORM_YN_YLO);
        Fp* yn_yhi = u8_ptr(U8_NORM_YN_YHI);
        Fp* yn_r = u12_ptr(U12_NORM_YN_R);
        Fp* yn_s = tbl_span(T1_NORM_YN_S).data();
        Fp* yn_d0 = u16_ptr(U16_NORM_YN_D0);
        Fp* yn_d1 = u16_ptr(U16_NORM_YN_D1);

        std::atomic<int> norm3_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (tier.B_norm >= 32U)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/true, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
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
                        th.add16(nm_ylo[idx].v);
                        th.add8(nm_yhi[idx].v);
                        th.add12(nm_r[idx].v);
                        th.add16(nm_d0[idx].v);
                        th.add16(nm_d1[idx].v);
                        th.add16(nm_d2[idx].v);

                        const int64_t acc_yn = static_cast<int64_t>(bus.N_mid[idx]) * static_cast<int64_t>(gam[c]);
                        Fp yn_d2_dummy;
                        sat_round_shift12_elem(acc_yn, yn_ylo[idx], yn_yhi[idx], yn_r[idx],
                                               yn_s[idx], yn_d0[idx], yn_d1[idx], yn_d2_dummy);
                        if (!yn_d2_dummy.is_zero()) {
                            norm3_err.store(1, std::memory_order_relaxed);
                        }
                        th.add16(yn_ylo[idx].v);
                        th.add8(yn_yhi[idx].v);
                        th.add12(yn_r[idx].v);
                        th.add16(yn_d0[idx].v);
                        th.add16(yn_d1[idx].v);
                        if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
                    }
                }
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(norm3_err.load(std::memory_order_relaxed) == 0);
    }
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->U_eff);
        release_vec(disposable_bus_opt->N_mid);
        release_vec(disposable_bus_opt->sigma_grp);
        release_vec(disposable_bus_opt->h_half);
        release_vec(disposable_bus_opt->b_odd);
        release_vec(disposable_bus_opt->r_inv);
        release_vec(disposable_bus_opt->rem_inv);
        release_vec(disposable_bus_opt->r_slot);
        trim_disposable_thp();
        trim_host_heap();
    }

    // --- Step 3B: RoPE (LSB-Parity Optimization #11; zero committed cos/sin fn_idx/fn_val!) ---
    copy_i32_to_fp(bus.U_rope, tbl_span(T1_U_ROPE));
    {
        Fp* yr_lo = u16_ptr(U16_ROPE_Y_LO);
        Fp* yr_hi = u8_ptr(U8_ROPE_Y_HI);
        const size_t r3 = static_cast<size_t>(tier.B_rope) * T * D;
#if defined(_OPENMP)
#pragma omp parallel if (r3 >= 16384)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/false, /*need8=*/true);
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
                th.add16(lo);
                th.add8(hi);
                if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }

        Fp* qrot_lo = u16_ptr(U16_ROPE_QROT_LO);
        Fp* qrot_hi = u8_ptr(U8_ROPE_QROT_HI);
        Fp* phi_p = u16_ptr(U16_ROPE_PHI);
        Fp* lo_p = u16_ptr(U16_ROPE_LOROT);
        Fp* cr_lo = u16_ptr(U16_ROPE_CR_LO);
        Fp* cr_hi = tbl_span(T1_ROPE_CR_HI).data();
        Fp* sr_lo = u16_ptr(U16_ROPE_SR_LO);
        Fp* sr_hi = tbl_span(T1_ROPE_SR_HI).data();
        Fp* r_crot = u12_ptr(U12_ROPE_R_CROT);
        Fp* r_srot = u12_ptr(U12_ROPE_R_SROT);
        Fp* ye_s = tbl_span(T1_ROPE_YE_S).data();
        Fp* ye_d0 = u16_ptr(U16_ROPE_YE_D0);
        Fp* ye_d1 = u16_ptr(U16_ROPE_YE_D1);
        Fp* r_ye = u12_ptr(U12_ROPE_R_YE);
        Fp* yo_s = tbl_span(T1_ROPE_YO_S).data();
        Fp* yo_d0 = u16_ptr(U16_ROPE_YO_D0);
        Fp* yo_d1 = u16_ptr(U16_ROPE_YO_D1);
        Fp* r_yo = u12_ptr(U12_ROPE_R_YO);

        std::atomic<int> rope_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (tier.B_rope >= 16U)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/true, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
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
                        if (qr >= (1U << 24) || pr >= T_U16_SIZE || lr >= T_U16_SIZE) {
                            rope_err.store(1, std::memory_order_relaxed);
                            continue;
                        }
                        const uint64_t ql = qr & 0xFFFFULL;
                        const uint64_t qh = (qr >> 16) & 0xFFULL;
                        qrot_lo[ih] = Fp::from_raw_unchecked(ql);
                        qrot_hi[ih] = Fp::from_raw_unchecked(qh);
                        phi_p[ih] = Fp::from_raw_unchecked(pr);
                        lo_p[ih] = Fp::from_raw_unchecked(lr);
                        th.add16(ql);
                        th.add8(qh);
                        th.add16(pr);
                        th.add16(lr);

                        const int64_t acc_c = static_cast<int64_t>(bus.c_raw[ih]) * amp + Q12_HALF;
                        const int64_t cr = acc_c >> Q12_SHIFT;
                        const uint64_t rc = static_cast<uint64_t>(acc_c - (cr << Q12_SHIFT));
                        if (cr != bus.c_rot[ih] || cr < -65536LL || cr > 65535LL || rc >= T_U12_SIZE) {
                            rope_err.store(2, std::memory_order_relaxed);
                            continue;
                        }
                        const uint64_t cr_sh = static_cast<uint64_t>(cr + 65536LL);
                        const uint64_t crl = cr_sh & 0xFFFFULL;
                        cr_lo[ih] = Fp::from_raw_unchecked(crl);
                        cr_hi[ih] = Fp::from_raw_unchecked((cr_sh >> 16) & 1ULL);
                        r_crot[ih] = Fp::from_raw_unchecked(rc);
                        th.add16(crl);
                        th.add12(rc);

                        const int64_t acc_s = static_cast<int64_t>(bus.s_raw[ih]) * amp + Q12_HALF;
                        const int64_t sr = acc_s >> Q12_SHIFT;
                        const uint64_t rs = static_cast<uint64_t>(acc_s - (sr << Q12_SHIFT));
                        if (sr != bus.s_rot[ih] || sr < -65536LL || sr > 65535LL || rs >= T_U12_SIZE) {
                            rope_err.store(3, std::memory_order_relaxed);
                            continue;
                        }
                        const uint64_t sr_sh = static_cast<uint64_t>(sr + 65536LL);
                        const uint64_t srl = sr_sh & 0xFFFFULL;
                        sr_lo[ih] = Fp::from_raw_unchecked(srl);
                        sr_hi[ih] = Fp::from_raw_unchecked((sr_sh >> 16) & 1ULL);
                        r_srot[ih] = Fp::from_raw_unchecked(rs);
                        th.add16(srl);
                        th.add12(rs);

                        const int64_t ue = static_cast<int64_t>(bus.U_rope[base_d + 2U * m]);
                        const int64_t uo = static_cast<int64_t>(bus.U_rope[base_d + 2U * m + 1U]);
                        Fp dum_lo, dum_hi, dum_d2;
                        sat_round_shift12_elem(ue * cr - uo * sr, dum_lo, dum_hi, r_ye[ih],
                                               ye_s[ih], ye_d0[ih], ye_d1[ih], dum_d2);
                        if (!dum_d2.is_zero()) rope_err.store(4, std::memory_order_relaxed);
                        th.add12(r_ye[ih].v);
                        th.add16(ye_d0[ih].v);
                        th.add16(ye_d1[ih].v);

                        sat_round_shift12_elem(ue * sr + uo * cr, dum_lo, dum_hi, r_yo[ih],
                                               yo_s[ih], yo_d0[ih], yo_d1[ih], dum_d2);
                        if (!dum_d2.is_zero()) rope_err.store(5, std::memory_order_relaxed);
                        th.add12(r_yo[ih].v);
                        th.add16(yo_d0[ih].v);
                        th.add16(yo_d1[ih].v);
                        if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
                    }
                }
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(rope_err.load(std::memory_order_relaxed) == 0);
    }
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->q_rot);
        release_vec(disposable_bus_opt->phi_rot);
        release_vec(disposable_bus_opt->lo_rot);
        release_vec(disposable_bus_opt->c_rot);
        release_vec(disposable_bus_opt->s_rot);
        trim_disposable_thp();
    }

    // --- Step 3C: SwiGLU (zero committed fn_idx/fn_val!) ---
    {
        const size_t n = bus.U_gate.size();
        auto ug_sp = tbl_span(T1_U_GATE);
        auto vu_sp = tbl_span(T1_V_UP);
        Fp* x_lo = u16_ptr(U16_SWI_X_LO);
        Fp* x_hi = tbl_span(T1_SWI_X_HI).data();
        Fp* s_neg = tbl_span(T1_SWI_S_NEG).data();
        Fp* s_pos = tbl_span(T1_SWI_S_POS).data();
        Fp* sd0 = u16_ptr(U16_SWI_SD0);
        Fp* sd1 = u16_ptr(U16_SWI_SD1);
        Fp* y_lo = u16_ptr(U16_SWI_YLO);
        Fp* y_hi = u8_ptr(U8_SWI_YHI);
        Fp* r_p = u12_ptr(U12_SWI_R);
        Fp* y_s = tbl_span(T1_SWI_Y_S).data();
        Fp* d0 = u16_ptr(U16_SWI_D0);
        Fp* d1 = u16_ptr(U16_SWI_D1);
        Fp* d2 = u8_ptr(U8_SWI_D2);
        Fp* ug_fp = ug_sp.data();
        Fp* vu_fp = vu_sp.data();

        std::atomic<int> swi_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (n >= 16384)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/true, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                const size_t ui = static_cast<size_t>(i);
                const int32_t g = bus.U_gate[ui];
                const int32_t vu = bus.V_up[ui];
                ug_fp[ui] = Fp::from_signed(g);
                vu_fp[ui] = Fp::from_signed(vu);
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
                const uint64_t xlo_v = xi & 0xFFFFULL;
                const uint64_t sd0_v = ds & 0xFFFFULL;
                const uint64_t sd1_v = (ds >> 16) & 0xFFFFULL;
                x_lo[ui] = Fp::from_raw_unchecked(xlo_v);
                x_hi[ui] = Fp::from_raw_unchecked((xi >> 16) & 1U);
                s_neg[ui] = Fp::from_raw_unchecked(sn);
                s_pos[ui] = Fp::from_raw_unchecked(sp);
                sd0[ui] = Fp::from_raw_unchecked(sd0_v);
                sd1[ui] = Fp::from_raw_unchecked(sd1_v);
                th.add16(xlo_v);
                th.add16(sd0_v);
                th.add16(sd1_v);

                const int64_t prod = static_cast<int64_t>(bus.S_silu[ui]) * static_cast<int64_t>(vu);
                Fp d2_fp;
                sat_round_shift12_elem(prod, y_lo[ui], y_hi[ui], r_p[ui], y_s[ui], d0[ui], d1[ui], d2_fp);
                if (d2_fp.v >= 256ULL) {
                    swi_err.store(1, std::memory_order_relaxed);
                    continue;
                }
                d2[ui] = d2_fp;
                th.add16(y_lo[ui].v);
                th.add8(y_hi[ui].v);
                th.add12(r_p[ui].v);
                th.add16(d0[ui].v);
                th.add16(d1[ui].v);
                th.add8(d2_fp.v);
                if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(swi_err.load(std::memory_order_relaxed) == 0);
    }
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->S_silu);
        trim_disposable_thp();
    }

    // --- Step 4: Folded Lower-Triangular (T^2/2) + Diagonal (T/2) AttentionPool (zero committed exp fn_idx/fn_val!) ---
    copy_i32_to_fp(bus.Q_attn, tbl_span(T1_Q_ATTN));
    copy_i32_to_fp(bus.K_attn, tbl_span(T1_K_ATTN));
    copy_i32_to_fp(bus.V_attn, tbl_span(T1_V_ATTN));
    copy_i64_to_fp(bus.Acc_attn, tbl_span(T1_ACC_ATTN));
    copy_i64_to_fp(bus.m_max, tbl_span(T1_ATTN_MMAX));
    copy_u32_to_fp(bus.j_peak, tbl_span(T1_ATTN_JPEAK));
    copy_i64_to_fp(bus.Z_attn, tbl_span(T1_ATTN_Z));
    {
        auto mwin_sp = tbl_span(T1_ATTN_MWIN);
        auto sqk_sp = tbl_span(T1_ATTN_SQK);
        auto udiff_sp = tbl_span(T1_ATTN_UDIFF);
        auto bbig_sp = tbl_span(T1_ATTN_BBIG);
        auto etri_sp = tbl_span(T1_ATTN_E_TRI);
        auto sqkd_sp = tbl_span(T1_ATTN_SQK_DIAG);
        auto bbigd_sp = tbl_span(T1_ATTN_BBIG_DIAG);
        auto ediag_sp = tbl_span(T1_ATTN_E_DIAG);
        auto bpktri_sp = tbl_span(T1_ATTN_BPK_TRI);
        auto apk_sp = tbl_span(T1_ATTN_APK);
        auto bpk_sp = tbl_span(T1_ATTN_BPK);
        auto mpeak_sp = tbl_span(T1_M_ATTN_PEAK);

        Fp* qh_ylo = u16_ptr(U16_ATTN_QH_YLO);
        Fp* qh_yhi = u8_ptr(U8_ATTN_QH_YHI);
        Fp* qh_r = u12_ptr(U12_ATTN_QH_R);
        Fp* qh_s = tbl_span(T1_ATTN_QH_S).data();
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

        Fp* sqkd0 = u16_ptr(U16_ATTN_SQKD_L0);
        Fp* sqkd1 = u16_ptr(U16_ATTN_SQKD_L1);
        Fp* sqkd2 = u16_ptr(U16_ATTN_SQKD_L2);
        Fp* rqkd_p = u12_ptr(U12_ATTN_R_QK_DIAG);
        Fp* uidxd_p = u16_ptr(U16_ATTN_UIDX_D);
        Fp* dbd0 = u16_ptr(U16_ATTN_DBIGD_L0);
        Fp* dbd1 = u16_ptr(U16_ATTN_DBIGD_L1);
        Fp* dbd2 = u16_ptr(U16_ATTN_DBIGD_L2);

        Fp* dpk0 = u16_ptr(U16_ATTN_DPK_L0);
        Fp* dpk1 = u8_ptr(U8_ATTN_DPK_L1);

        std::atomic<int> attn_err{0};
#if defined(_OPENMP)
#pragma omp parallel if (tier.B_attn >= 8U)
#endif
        {
            ThreadHist th(/*need16=*/true, /*need12=*/true, /*need8=*/true);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (int64_t h_i = 0; h_i < static_cast<int64_t>(tier.B_attn); ++h_i) {
                const uint32_t h = static_cast<uint32_t>(h_i);
                const int64_t qsc = static_cast<int64_t>(model.q_scale[h]);

                // 3D (B_attn, T, D)
                for (uint32_t t = 0; t < T; ++t) {
                    const uint64_t two_z = static_cast<uint64_t>(2LL * bus.Z_attn[static_cast<size_t>(h) * T + t]);
                    if (two_z < 1ULL) attn_err.store(1, std::memory_order_relaxed);
                    const size_t base = (static_cast<size_t>(h) * T + t) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        const size_t idx = base + c;
                        Fp d2_dum;
                        sat_round_shift12_elem(static_cast<int64_t>(bus.Q_attn[idx]) * qsc,
                                               qh_ylo[idx], qh_yhi[idx], qh_r[idx], qh_s[idx],
                                               qh_d0[idx], qh_d1[idx], d2_dum);
                        if (!d2_dum.is_zero()) attn_err.store(2, std::memory_order_relaxed);
                        th.add16(qh_ylo[idx].v);
                        th.add8(qh_yhi[idx].v);
                        th.add12(qh_r[idx].v);
                        th.add16(qh_d0[idx].v);
                        th.add16(qh_d1[idx].v);

                        const uint64_t o_u24 =
                            static_cast<uint64_t>(static_cast<int64_t>(bus.O_attn[idx]) + INT24_MAX + 1LL);
                        const uint64_t olo = o_u24 & 0xFFFFULL;
                        const uint64_t ohi = (o_u24 >> 16) & 0xFFULL;
                        oa_ylo[idx] = Fp::from_raw_unchecked(olo);
                        oa_yhi[idx] = Fp::from_raw_unchecked(ohi);
                        th.add16(olo);
                        th.add8(ohi);

                        const uint64_t rem = bus.rem_attn[idx];
                        if (rem >= two_z || (two_z >> 32) >= 256ULL) {
                            attn_err.store(3, std::memory_order_relaxed);
                            continue;
                        }
                        const uint64_t rg = two_z - 1ULL - rem;
                        const uint64_t v_ra0 = rem & 0xFFFFULL;
                        const uint64_t v_ra1 = (rem >> 16) & 0xFFFFULL;
                        const uint64_t v_ra2 = (rem >> 32) & 0xFFULL;
                        const uint64_t v_rg0 = rg & 0xFFFFULL;
                        const uint64_t v_rg1 = (rg >> 16) & 0xFFFFULL;
                        const uint64_t v_rg2 = (rg >> 32) & 0xFFULL;
                        ra0[idx] = Fp::from_raw_unchecked(v_ra0);
                        ra1[idx] = Fp::from_raw_unchecked(v_ra1);
                        ra2[idx] = Fp::from_raw_unchecked(v_ra2);
                        rg0[idx] = Fp::from_raw_unchecked(v_rg0);
                        rg1[idx] = Fp::from_raw_unchecked(v_rg1);
                        rg2[idx] = Fp::from_raw_unchecked(v_rg2);
                        th.add16(v_ra0);
                        th.add16(v_ra1);
                        th.add8(v_ra2);
                        th.add16(v_rg0);
                        th.add16(v_rg1);
                        th.add8(v_rg2);
                        if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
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

                        mwin_sp[dst_ab] = Fp::from_raw_unchecked(bus.M_win[src_ij]);
                        sqk_sp[dst_ab] = Fp::from_signed(bus.S_qk[src_ij]);
                        udiff_sp[dst_ab] = Fp::from_signed(bus.u_diff[src_ij]);
                        bbig_sp[dst_ab] = Fp::from_raw_unchecked(bus.b_big[src_ij]);
                        etri_sp[dst_ab] = Fp::from_raw_unchecked(bus.E_attn[src_ij]);

                        const uint32_t di = bus.d_in[src_ij];
                        const uint32_t do_ = bus.d_out[src_ij];
                        if (di >= (1U << 24) || do_ >= (1U << 24)) attn_err.store(4, std::memory_order_relaxed);
                        const uint64_t v_din0 = di & 0xFFFFULL, v_din1 = (di >> 16) & 0xFFULL;
                        const uint64_t v_dout0 = do_ & 0xFFFFULL, v_dout1 = (do_ >> 16) & 0xFFULL;
                        din0[dst_ab] = Fp::from_raw_unchecked(v_din0);
                        din1[dst_ab] = Fp::from_raw_unchecked(v_din1);
                        dout0[dst_ab] = Fp::from_raw_unchecked(v_dout0);
                        dout1[dst_ab] = Fp::from_raw_unchecked(v_dout1);
                        th.add16(v_din0);
                        th.add8(v_din1);
                        th.add16(v_dout0);
                        th.add8(v_dout1);

                        const int64_t sqk_sh_i = bus.S_qk[src_ij] + static_cast<int64_t>(kShift47);
                        if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
                            attn_err.store(5, std::memory_order_relaxed);
                        }
                        const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                        const uint64_t v_sqk0 = sqk_sh & 0xFFFFULL;
                        const uint64_t v_sqk1 = (sqk_sh >> 16) & 0xFFFFULL;
                        const uint64_t v_sqk2 = (sqk_sh >> 32) & 0xFFFFULL;
                        sqk0[dst_ab] = Fp::from_raw_unchecked(v_sqk0);
                        sqk1[dst_ab] = Fp::from_raw_unchecked(v_sqk1);
                        sqk2[dst_ab] = Fp::from_raw_unchecked(v_sqk2);
                        th.add16(v_sqk0);
                        th.add16(v_sqk1);
                        th.add16(v_sqk2);

                        const int64_t rqk_v = bus.r_qk[src_ij];
                        const uint32_t ui_v = bus.u_idx[src_ij];
                        if (rqk_v < 0LL || rqk_v >= 4096LL || ui_v >= T_U16_SIZE) {
                            attn_err.store(6, std::memory_order_relaxed);
                            continue;
                        }
                        rqk_p[dst_ab] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqk_v));
                        uidx_p[dst_ab] = Fp::from_raw_unchecked(ui_v);
                        th.add12(static_cast<uint64_t>(rqk_v));
                        th.add16(ui_v);

                        if (bus.d_big[src_ij] < 0LL || static_cast<uint64_t>(bus.d_big[src_ij]) >= (1ULL << 48)) {
                            attn_err.store(7, std::memory_order_relaxed);
                        }
                        const uint64_t dbg = static_cast<uint64_t>(bus.d_big[src_ij]);
                        const uint64_t v_db0 = dbg & 0xFFFFULL;
                        const uint64_t v_db1 = (dbg >> 16) & 0xFFFFULL;
                        const uint64_t v_db2 = (dbg >> 32) & 0xFFFFULL;
                        db0[dst_ab] = Fp::from_raw_unchecked(v_db0);
                        db1[dst_ab] = Fp::from_raw_unchecked(v_db1);
                        db2[dst_ab] = Fp::from_raw_unchecked(v_db2);
                        th.add16(v_db0);
                        th.add16(v_db1);
                        th.add16(v_db2);
                        if (++th.pending >= kHistFlushStep) th.flush(counts_u16, counts_u12, counts_u8);
                    }
                }

                // Upper-half Diagonal (B_attn, T/2): t = T/2 + a, j = T/2 + a
                for (uint32_t a = 0; a < Th; ++a) {
                    const uint32_t t_orig = Th + a;
                    const size_t src_ij = (static_cast<size_t>(h) * T + t_orig) * T + t_orig;
                    const size_t dst_d = static_cast<size_t>(h) * Th + a;

                    sqkd_sp[dst_d] = Fp::from_signed(bus.S_qk[src_ij]);
                    bbigd_sp[dst_d] = Fp::from_raw_unchecked(bus.b_big[src_ij]);
                    ediag_sp[dst_d] = Fp::from_raw_unchecked(bus.E_attn[src_ij]);

                    const int64_t sqk_sh_i = bus.S_qk[src_ij] + static_cast<int64_t>(kShift47);
                    if (sqk_sh_i < 0LL || static_cast<uint64_t>(sqk_sh_i) >= (1ULL << 48)) {
                        attn_err.store(8, std::memory_order_relaxed);
                    }
                    const uint64_t sqk_sh = static_cast<uint64_t>(sqk_sh_i);
                    const uint64_t v_sqkd0 = sqk_sh & 0xFFFFULL;
                    const uint64_t v_sqkd1 = (sqk_sh >> 16) & 0xFFFFULL;
                    const uint64_t v_sqkd2 = (sqk_sh >> 32) & 0xFFFFULL;
                    sqkd0[dst_d] = Fp::from_raw_unchecked(v_sqkd0);
                    sqkd1[dst_d] = Fp::from_raw_unchecked(v_sqkd1);
                    sqkd2[dst_d] = Fp::from_raw_unchecked(v_sqkd2);
                    th.add16(v_sqkd0);
                    th.add16(v_sqkd1);
                    th.add16(v_sqkd2);

                    const int64_t rqkd_v = bus.r_qk[src_ij];
                    const uint32_t uid_v = bus.u_idx[src_ij];
                    if (rqkd_v < 0LL || rqkd_v >= 4096LL || uid_v >= T_U16_SIZE) {
                        attn_err.store(8, std::memory_order_relaxed);
                        continue;
                    }
                    rqkd_p[dst_d] = Fp::from_raw_unchecked(static_cast<uint64_t>(rqkd_v));
                    uidxd_p[dst_d] = Fp::from_raw_unchecked(uid_v);
                    th.add12(static_cast<uint64_t>(rqkd_v));
                    th.add16(uid_v);

                    const uint64_t dbg = static_cast<uint64_t>(bus.d_big[src_ij]);
                    const uint64_t v_dbd0 = dbg & 0xFFFFULL;
                    const uint64_t v_dbd1 = (dbg >> 16) & 0xFFFFULL;
                    const uint64_t v_dbd2 = (dbg >> 32) & 0xFFFFULL;
                    dbd0[dst_d] = Fp::from_raw_unchecked(v_dbd0);
                    dbd1[dst_d] = Fp::from_raw_unchecked(v_dbd1);
                    dbd2[dst_d] = Fp::from_raw_unchecked(v_dbd2);
                    th.add16(v_dbd0);
                    th.add16(v_dbd1);
                    th.add16(v_dbd2);
                }

                // Per-row peak routing (B_attn, T)
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t ht = static_cast<size_t>(h) * T + t;
                    const uint32_t jp = bus.j_peak[ht];
                    const uint32_t b_t_hi = (t >= Th) ? 1U : 0U;
                    const uint32_t b_tri = (b_t_hi == 1U && jp == t) ? 0U : 1U;
                    bpktri_sp[ht] = Fp::from_raw_unchecked(b_tri);
                    if (b_tri == 1U) {
                        const uint32_t apk = (b_t_hi == 0U) ? t : (T - 1U - t);
                        const uint32_t bpk = (b_t_hi == 0U) ? jp : (T - 1U - jp);
                        if (t < jp + b_t_hi) {
                            attn_err.store(9, std::memory_order_relaxed);
                            continue;
                        }
                        const uint32_t dpk = t - jp - b_t_hi;
                        apk_sp[ht] = Fp::from_raw_unchecked(apk);
                        bpk_sp[ht] = Fp::from_raw_unchecked(bpk);
                        const uint64_t v_dpk0 = dpk & 0xFFFFULL;
                        const uint64_t v_dpk1 = (dpk >> 16) & 0xFFULL;
                        dpk0[ht] = Fp::from_raw_unchecked(v_dpk0);
                        dpk1[ht] = Fp::from_raw_unchecked(v_dpk1);
                        th.add16(v_dpk0);
                        th.add8(v_dpk1);
                        const size_t dst_ab = (static_cast<size_t>(h) * Th + apk) * T + bpk;
                        mpeak_sp[dst_ab] += Fp::one();
                    } else {
                        apk_sp[ht] = Fp::zero();
                        bpk_sp[ht] = Fp::zero();
                        dpk0[ht] = Fp::zero();
                        dpk1[ht] = Fp::zero();
                        th.add16(0ULL);
                        th.add8(0ULL);
                    }
                }
            }
            th.flush(counts_u16, counts_u12, counts_u8);
        }
        ARCHZKP_CHECK(attn_err.load(std::memory_order_relaxed) == 0);
    }

    // Finalize unified T_u16 histogram (II.4) from fused thread-local counts (ZERO post-pack DDR5 sweep!)
    // including exact implicit zero-padding counts (pow2_domain - exact_elems) per query segment!
    {
        std::chrono::steady_clock::time_point hm0{};
        if (prof != nullptr) hm0 = std::chrono::steady_clock::now();
        uint64_t expected_u16_tot = 0ULL;
        for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
            counts_u16[0] += (plan.u16_plan.chunk_lens[c] - plan.u16_plan.chunk_used[c]);
            expected_u16_tot += plan.u16_plan.chunk_lens[c];
        }
        uint64_t expected_u12_tot = 0ULL;
        for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
            counts_u12[0] += (plan.u12_plan.chunk_lens[c] - plan.u12_plan.chunk_used[c]);
            expected_u12_tot += plan.u12_plan.chunk_lens[c];
        }
        uint64_t expected_u8_tot = 0ULL;
        for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
            counts_u8[0] += (plan.u8_plan.chunk_lens[c] - plan.u8_plan.chunk_used[c]);
            expected_u8_tot += plan.u8_plan.chunk_lens[c];
        }

        uint64_t got_u16 = 0ULL;
        for (uint64_t v : counts_u16) got_u16 += v;
        uint64_t got_u12 = 0ULL;
        for (uint64_t v : counts_u12) got_u12 += v;
        uint64_t got_u8 = 0ULL;
        for (uint64_t v : counts_u8) got_u8 += v;
        ARCHZKP_CHECK(got_u16 == expected_u16_tot);
        ARCHZKP_CHECK(got_u12 == expected_u12_tot);
        ARCHZKP_CHECK(got_u8 == expected_u8_tot);

        for (uint32_t v = 0U; v < T_U12_SIZE; ++v) {
            const uint64_t cnt = counts_u12[v];
            counts_u16[v] += cnt;
            counts_u16[16U * v] += cnt;
        }
        for (uint32_t v = 0U; v < 256U; ++v) {
            const uint64_t cnt = counts_u8[v];
            counts_u16[v] += cnt;
            counts_u16[256U * v] += cnt;
        }

        auto m_u16 = tbl_span(T1_M_U16);
        for (uint32_t b = 0U; b < T_U16_SIZE; ++b) {
            m_u16[b] = Fp(counts_u16[b]);
        }
        if (prof != nullptr) {
            prof->tree1_mult_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - hm0).count();
        }
    }
    release_attn_inputs();

    // Move dense_fp directly into Tree 1 (ZERO duplicate 13.1 GiB host buffer, ZERO memcpy!)
    std::chrono::steady_clock::time_point cpu_c0{};
    if (prof != nullptr) {
        cpu_c0 = std::chrono::steady_clock::now();
        const double pack_wall = std::chrono::duration<double, std::milli>(cpu_c0 - cpu_pack_t0).count();
        const double mult_delta = prof->tree1_mult_ms - cpu_mult_before;
        prof->tree1_pack_ms += std::max(0.0, pack_wall - mult_delta);
    }
    out.tree1 = JointMasterTree::commit_fp_owned(plan.tree1_layout, online_prf_seed, std::move(dense_fp), prefer_cuda);
    if (prof != nullptr) {
        prof->tree1_commit_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpu_c0).count();
    }
    trim_host_heap();
    return out;
}

// ============================================================================
// 6B. Tree 1 Jagged Sink Setup & Pre-Tree-2 LogUp* Endpoint ZeroChecks
// ============================================================================

struct Tree1JaggedAliases {
    uint32_t dg_l0_2d = 0;
    uint32_t dg_l1_2d = 0;
    uint32_t rope_phi = 0;
    uint32_t swi_xlo = 0;
    uint32_t attn_uidx = 0;
    uint32_t attn_uidx_d = 0;
};

struct FnEvalTarget {
    std::vector<ExtField> eval_point;
    HiddenScalarRef val_ref;
};

Tree1JaggedAliases configure_tree1_jagged_sink(JaggedTreeClaimSink& sink,
                                               const TokenizerDims& tok_dims,
                                               const SessionDims& sdims,
                                               const OnlinePoolPlan& plan) {
    const uint32_t l_V = log2_exact_u64(tok_dims.V_pad);
    const uint32_t l_K = log2_exact_u64(sdims.K_pad);
    const uint64_t kv_exact = static_cast<uint64_t>(sdims.K_pad) * tok_dims.V_tok;

    sink.set_2d_strided(T1_Z_LOGIT_K, sdims.K_pad, tok_dims.V_tok, l_V);

    Tree1JaggedAliases al;
    al.dg_l0_2d = sink.add_subslice_alias(
        plan.t1_u16_base + plan.dg_l0_chunk, plan.dg_l0_offset, kv_exact, l_K + l_V);
    sink.set_2d_strided(al.dg_l0_2d, sdims.K_pad, tok_dims.V_tok, l_V);
    al.dg_l1_2d = sink.add_subslice_alias(
        plan.t1_u8_base + plan.dg_l1_chunk, plan.dg_l1_offset, kv_exact, l_K + l_V);
    sink.set_2d_strided(al.dg_l1_2d, sdims.K_pad, tok_dims.V_tok, l_V);

    auto reg_u16_alias = [&](U16SliceId sid) -> uint32_t {
        const auto& pl = plan.u16_plan.slice(sid);
        return sink.add_subslice_alias(plan.t1_u16_base + pl.chunk_idx, pl.offset, pl.num_elems, pl.log2_elems);
    };
    al.rope_phi = reg_u16_alias(U16_ROPE_PHI);
    al.swi_xlo = reg_u16_alias(U16_SWI_X_LO);
    al.attn_uidx = reg_u16_alias(U16_ATTN_UIDX);
    al.attn_uidx_d = reg_u16_alias(U16_ATTN_UIDX_D);
    return al;
}

VirtualExtColData tree1_slice_data(const JaggedTreeClaimSink& sink, uint32_t table_id,
                                  size_t offset, size_t count) {
    const auto& entry = sink.logical_tables[table_id];
    ARCHZKP_CHECK(offset <= entry.exact_elems && count <= entry.exact_elems - offset);
    if (auto compact = sink.compact_slice_fp(table_id, entry.log2_domain); compact.source != nullptr) {
        return {.compact_fp = {compact.source, compact.elem_offset + offset, count, 0, 0}};
    }
    return {.fp_data = sink.raw_slice_fp(table_id).subspan(offset, count)};
}

std::span<const Fp> tree1_host_slice(const JaggedTreeClaimSink& sink, uint32_t table_id,
                                     size_t offset, size_t count, std::vector<Fp>& decoded) {
    if (const auto raw = sink.raw_slice_fp(table_id); !raw.empty()) return raw.subspan(offset, count);
    decoded.resize(count);
    sink.read_slice_fp(table_id, offset, decoded);
    return decoded;
}

inline std::array<ExtField, 4> eval_srs12_local(const ExtField& acc,
                                                const ExtField& y_lo,
                                                const ExtField& y_hi,
                                                const ExtField& r,
                                                const ExtField& s,
                                                const ExtField& d0,
                                                const ExtField& d1,
                                                const ExtField& d2) noexcept {
    const ExtField ext_one = ExtField::one();
    const ExtField ext_two(Fp::from_raw_unchecked(2ULL));
    const ExtField ext_16(Fp::from_raw_unchecked(kShift16));
    const ExtField ext_23(Fp::from_raw_unchecked(kShift23));
    const ExtField y = y_lo + ext_16 * y_hi - ext_23;
    const ExtField d = d0 + ext_16 * d1 + ExtField(Fp::from_raw_unchecked(kShift32)) * d2;
    const ExtField om_s = ext_one - s;
    const ExtField sgn = ext_one - ext_two * s;
    return {
        s * om_s,
        acc + ExtField(Fp::from_raw_unchecked(2048ULL)) - (ExtField(Fp::from_raw_unchecked(4096ULL)) * (y + sgn * d) + r),
        om_s * d * (ExtField(Fp::from_raw_unchecked(kShift23 - 1ULL)) - y),
        s * d * (y + ext_23),
    };
}

// Run ZC[12], ZC[13], ZC[15], ZC[16] right after Tree 1 commitment (they depend ONLY on Tree 0 & Tree 1!)
// so their 5 LogUp* evaluation endpoints (r_s, val_ref_s) are fixed BEFORE Tree 2 commits T2_M_FN_PUSH!
template <bool IsProver, typename PcsSession, typename ProofT>
std::array<FnEvalTarget, NUM_FN_SLICES> run_pre_tree2_fn_zcs(const TierConfig& tier,
                                                             const SessionDims& sdims,
                                                             const OnlinePoolPlan& plan,
                                                             PcsSession& pcs,
                                                             JaggedTreeClaimSink& t1_sink,
                                                             Transcript& tr,
                                                             ProofT& proof_inout,
                                                             const BatchWitnessBus* bus_opt
#if defined(ARCHZKP_CUDA_ENABLED)
                                                             , cuda::GpuTree1FnPlanes* gpu_planes = nullptr
#endif
                                                             , PoolsProfile* prof = nullptr
                                                             ) {
    if constexpr (!IsProver) {
        (void)prof;
    }
    const uint32_t D = tier.D;
    const uint32_t Dh = D / 2U;
    const uint32_t T = sdims.T;
    const uint32_t Th = T / 2U;

    const Fp fp_16 = Fp::from_raw_unchecked(kShift16);
    const Fp fp_32 = Fp::from_raw_unchecked(kShift32);
    const Fp fp_47 = Fp::from_raw_unchecked(kShift47);
    const Fp fp_2048 = Fp::from_raw_unchecked(2048ULL);
    const Fp fp_4096 = Fp::from_raw_unchecked(4096ULL);
    const Fp fp_131071 = Fp::from_raw_unchecked(131071ULL);
    const ExtField ext_one = ExtField::one();
    const ExtField ext_two(Fp::from_raw_unchecked(2ULL));
    const ExtField ext_16(fp_16);

    auto add_claim_t1 = [&](LinearForm lf) {
        if (!t1_sink.try_intercept_claim(lf)) {
            pcs.add_claim(std::move(lf));
        }
    };
    auto bind_u16 = [&](const HiddenScalarRef& href, U16SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u16_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u16_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };
    auto bind_u12 = [&](const HiddenScalarRef& href, U12SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u12_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u12_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };
    auto bind_u8 = [&](const HiddenScalarRef& href, U8SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u8_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u8_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };
    auto get_u16_fp = [&](U16SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u16_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u16_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u12_fp = [&](U12SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u12_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u12_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u8_fp = [&](U8SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u8_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u8_base + pl.chunk_idx, pl.offset, pl.num_elems);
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
                      std::span<const VirtualExtColData> virt_data = {}) -> ZeroCheckOutput {
        if constexpr (IsProver) {
            std::chrono::steady_clock::time_point z0{};
            if (prof != nullptr) z0 = std::chrono::steady_clock::now();
            auto [zp, zout] = prove_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, pcs, tr, nullptr, {}, virt_data, &t1_sink);
            if (prof != nullptr) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - z0).count();
                prof->zerocheck_ms += ms;
                prof->pre_t2_zc_ms += ms;
                prof->zc_each_ms[zc_idx] += ms;
            }
            proof_inout.zc_proofs[zc_idx] = std::move(zp);
            return std::move(zout);
        } else {
            (void)virt_data;
            return verify_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, proof_inout.zc_proofs[zc_idx],
                pcs, tr, nullptr, {}, &t1_sink);
        }
    };

    auto fp_plane = [](std::span<const Fp> host, const Fp* device, size_t offset, size_t n) -> VirtualExtColData {
#if defined(ARCHZKP_CUDA_ENABLED)
        if (device != nullptr) return {{}, {}, {device + offset, n}};
#else
        (void)device;
        (void)offset;
#endif
        ARCHZKP_CHECK(host.size() == n);
        return {{}, host};
    };

    std::array<FnEvalTarget, NUM_FN_SLICES> targets;

    // ZC[12]: s3/rope_half_pw (28 priv cols, 13 rels; c_raw & s_raw bridged via LogUp*!)
    {
        const ExtField eta = tr.squeeze_ext("s3/rope_half_eta");
        const std::vector<uint32_t> shp = {tier.B_rope, T, Dh};
        const std::array<PcsColRef, 28> priv = {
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
            // 12..25: 14 packed range slices
            mk_virt_ref("qrot_lo", shp), mk_virt_ref("qrot_hi", shp),
            mk_virt_ref("phi", shp), mk_virt_ref("lo_rot", shp),
            mk_virt_ref("cr_lo", shp), mk_virt_ref("sr_lo", shp),
            mk_virt_ref("r_crot", shp), mk_virt_ref("r_srot", shp),
            mk_virt_ref("ye_d0", shp), mk_virt_ref("ye_d1", shp), mk_virt_ref("r_ye", shp),
            mk_virt_ref("yo_d0", shp), mk_virt_ref("yo_d1", shp), mk_virt_ref("r_yo", shp),
            // 26..27: transient LogUp* LUT outputs (uncommitted!)
            mk_virt_ref("c_raw", shp), mk_virt_ref("s_raw", shp),
        };
        const std::array<PublicCol, 1> pub = {PublicCol::physical_index(shp, {1U}, "t_idx")};

        AlignedFpBuffer virt_buf;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t rh = static_cast<size_t>(tier.B_rope) * T * Dh;
            const Fp* device = nullptr;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (gpu_planes != nullptr) device = gpu_planes->rope.get();
#endif
            if (device == nullptr) {
                virt_buf = AlignedFpBuffer(8ULL * rh, /*zero_init_parallel=*/false);
                Fp* v0 = virt_buf.data();
                Fp* v1 = v0 + rh;
                Fp* v2 = v1 + rh;
                Fp* v3 = v2 + rh;
                Fp* v4 = v3 + rh;
                Fp* v5 = v4 + rh;
                Fp* v6 = v5 + rh;
                Fp* v7 = v6 + rh;
                const auto& pl_ylo = plan.u16_plan.slice(U16_ROPE_Y_LO);
                const auto& pl_yhi = plan.u8_plan.slice(U8_ROPE_Y_HI);
                constexpr size_t kStripe = 1ULL << 18U;
                std::vector<Fp> lo_stripe, hi_stripe;
                for (size_t first = 0; first < rh; first += kStripe) {
                    const size_t count = std::min(kStripe, rh - first);
                    const auto lo = tree1_host_slice(t1_sink, plan.t1_u16_base + pl_ylo.chunk_idx,
                                                     pl_ylo.offset + 2 * first, 2 * count, lo_stripe);
                    const auto hi = tree1_host_slice(t1_sink, plan.t1_u8_base + pl_yhi.chunk_idx,
                                                     pl_yhi.offset + 2 * first, 2 * count, hi_stripe);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 16384ULL)
#endif
                    for (int64_t ii = 0; ii < static_cast<int64_t>(count); ++ii) {
                        const size_t j = static_cast<size_t>(ii);
                        const size_t i = first + j;
                        v0[i] = Fp::from_signed(bus_opt->U_rope[2 * i]);
                        v1[i] = Fp::from_signed(bus_opt->U_rope[2 * i + 1]);
                        v2[i] = lo[2 * j];
                        v3[i] = hi[2 * j];
                        v4[i] = lo[2 * j + 1];
                        v5[i] = hi[2 * j + 1];
                        v6[i] = Fp::from_signed(bus_opt->c_raw[i]);
                        v7[i] = Fp::from_signed(bus_opt->s_raw[i]);
                    }
                }
            }
            auto rope_plane = [&](size_t index) {
                return fp_plane(device == nullptr ? virt_buf.span().subspan(index * rh, rh) : std::span<const Fp>{},
                                device, index * rh, rh);
            };
            vd = {
                rope_plane(0U), rope_plane(1U),
                rope_plane(2U), rope_plane(3U),
                rope_plane(4U), rope_plane(5U),
                get_u16_fp(U16_ROPE_QROT_LO), get_u8_fp(U8_ROPE_QROT_HI),
                get_u16_fp(U16_ROPE_PHI), get_u16_fp(U16_ROPE_LOROT),
                get_u16_fp(U16_ROPE_CR_LO), get_u16_fp(U16_ROPE_SR_LO),
                get_u12_fp(U12_ROPE_R_CROT), get_u12_fp(U12_ROPE_R_SROT),
                get_u16_fp(U16_ROPE_YE_D0), get_u16_fp(U16_ROPE_YE_D1), get_u12_fp(U12_ROPE_R_YE),
                get_u16_fp(U16_ROPE_YO_D0), get_u16_fp(U16_ROPE_YO_D1), get_u12_fp(U12_ROPE_R_YO),
                rope_plane(6U), rope_plane(7U),
            };
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_16, fp_32, fp_2048, fp_4096](
                            const ExtField* p, const ExtField* b) -> ExtField {
            const ExtField qrot = p[12] + ext_16 * p[13];
            const ExtField c_rot = p[16] + ext_16 * p[2] - ext_16;
            const ExtField s_rot = p[17] + ext_16 * p[3] - ext_16;
            const auto r_ye = eval_srs12_local(p[6] * c_rot - p[7] * s_rot, p[8], p[9], p[22], p[4], p[20], p[21], ExtField::zero());
            const auto r_yo = eval_srs12_local(p[6] * s_rot + p[7] * c_rot, p[10], p[11], p[25], p[5], p[23], p[24], ExtField::zero());
            const std::array<ExtField, 13> rels = {
                b[0] * p[0] - (ExtField(fp_32) * qrot + ext_16 * p[14] + p[15]),
                p[2] * (ext_one - p[2]),
                p[3] * (ext_one - p[3]),
                p[26] * p[1] + ExtField(fp_2048) - ExtField(fp_4096) * c_rot - p[18],
                p[27] * p[1] + ExtField(fp_2048) - ExtField(fp_4096) * s_rot - p[19],
                r_ye[0], r_ye[1], r_ye[2], r_ye[3],
                r_yo[0], r_yo[1], r_yo[2], r_yo[3],
            };
            return horner_batch_ext(rels, eta);
        };
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            bool has_acc = false;
            b.load_priv(16U).load_priv(2U).scale_fp(fp_16).add().add_fp(-fp_16).store_tmp(2U);
            b.load_priv(17U).load_priv(3U).scale_fp(fp_16).add().add_fp(-fp_16).store_tmp(3U);
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) {
                    gb.load_priv(6U).load_tmp(3U).mul().load_priv(7U).load_tmp(2U).mul().add();
                },
                10U, 11U, 25U, 5U, 23U, 24U, -1);
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) {
                    gb.load_priv(6U).load_tmp(2U).mul().load_priv(7U).load_tmp(3U).mul().sub();
                },
                8U, 9U, 22U, 4U, 20U, 21U, -1);
            b.load_priv(27U).load_priv(1U).mul().add_fp(fp_2048)
                .load_tmp(3U).scale_fp(fp_4096).sub().load_priv(19U).sub().horner_step(eta);
            b.load_priv(26U).load_priv(1U).mul().add_fp(fp_2048)
                .load_tmp(2U).scale_fp(fp_4096).sub().load_priv(18U).sub().horner_step(eta);
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            b.load_priv(2U).dup().one_minus().mul().horner_step(eta);
            b.load_pub(0U).load_priv(0U).mul()
                .load_priv(12U).load_priv(13U).scale_fp(fp_16).add().scale_fp(fp_32)
                .load_priv(14U).scale_fp(fp_16).add()
                .load_priv(15U).add()
                .sub().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(12, "s3/rope_half_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, vd);
        release_vec(vd);
        virt_buf.reset();
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_planes != nullptr) gpu_planes->rope.reset();
#endif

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
            add_claim_t1(std::move(l0));
            LinearForm l1;
            l1.add_hidden(zout.end_refs[7], ext_one);
            l1.add_table_eval(1U, T1_U_ROPE, pt_odd, -ext_one);
            add_claim_t1(std::move(l1));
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

        targets[FN_ROPE_COS] = {zout.endpoint, zout.end_refs[26]};
        targets[FN_ROPE_SIN] = {zout.endpoint, zout.end_refs[27]};
    }

    // ZC[13]: s3/swiglu_pw (16 priv cols, 11 rels; v_tab bridged via LogUp*!)
    {
        const ExtField eta = tr.squeeze_ext("s3/swi_eta");
        const std::vector<uint32_t> shp = {tier.B_swiglu, T, D};
        const std::array<PcsColRef, 16> priv = {
            mk_ref("U_gate", 1, T1_U_GATE, shp),
            mk_ref("V_up", 1, T1_V_UP, shp),
            mk_ref("x_hi", 1, T1_SWI_X_HI, shp),
            mk_ref("s_neg", 1, T1_SWI_S_NEG, shp),
            mk_ref("s_pos", 1, T1_SWI_S_POS, shp),
            mk_ref("ys_s", 1, T1_SWI_Y_S, shp),
            mk_virt_ref("x_lo", shp), mk_virt_ref("sd0", shp), mk_virt_ref("sd1", shp),
            mk_virt_ref("v_tab", shp),
            mk_virt_ref("ys_ylo", shp), mk_virt_ref("ys_yhi", shp), mk_virt_ref("ys_r", shp),
            mk_virt_ref("ys_d0", shp), mk_virt_ref("ys_d1", shp), mk_virt_ref("ys_d2", shp),
        };
        AlignedFpBuffer v_tab_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t n = static_cast<size_t>(tier.B_swiglu) * T * D;
            const Fp* device = nullptr;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (gpu_planes != nullptr) device = gpu_planes->swiglu.get();
#endif
            if (device == nullptr) {
                const auto& luts = PublicLuts::instance();
                v_tab_fp = AlignedFpBuffer(n, /*zero_init_parallel=*/false);
                Fp* vtab = v_tab_fp.data();
                const auto& pl = plan.u16_plan.slice(U16_SWI_X_LO);
                constexpr size_t kStripe = 1ULL << 18U;
                std::vector<Fp> lo_stripe, hi_stripe;
                for (size_t first = 0; first < n; first += kStripe) {
                    const size_t count = std::min(kStripe, n - first);
                    const auto lo = tree1_host_slice(t1_sink, plan.t1_u16_base + pl.chunk_idx,
                                                     pl.offset + first, count, lo_stripe);
                    const auto hi = tree1_host_slice(t1_sink, T1_SWI_X_HI, first, count, hi_stripe);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 16384ULL)
#endif
                    for (int64_t ii = 0; ii < static_cast<int64_t>(count); ++ii) {
                        const size_t j = static_cast<size_t>(ii);
                        const uint32_t xi = static_cast<uint32_t>(lo[j].v + (hi[j].v << 16));
                        vtab[first + j] = Fp::from_signed(luts.t_fn_out[T_FN_SILU_OFFSET + xi]);
                    }
                }
            }
            vd = {
                get_u16_fp(U16_SWI_X_LO), get_u16_fp(U16_SWI_SD0), get_u16_fp(U16_SWI_SD1),
                fp_plane(v_tab_fp.span(), device, 0ULL, n),
                get_u16_fp(U16_SWI_YLO), get_u8_fp(U8_SWI_YHI), get_u12_fp(U12_SWI_R),
                get_u16_fp(U16_SWI_D0), get_u16_fp(U16_SWI_D1), get_u8_fp(U8_SWI_D2),
            };
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_16, fp_131071](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField x_idx = p[6] + ext_16 * p[2];
            const ExtField d_silu = p[7] + ext_16 * p[8];
            const ExtField s_silu = (ext_one - p[3] - p[4]) * p[9] + p[4] * p[0];
            const auto r_srs = eval_srs12_local(s_silu * p[1], p[10], p[11], p[12], p[5], p[13], p[14], p[15]);
            const std::array<ExtField, 11> rels = {
                p[2] * (ext_one - p[2]),
                p[3] * (ext_one - p[3]),
                p[4] * (ext_one - p[4]),
                p[3] * p[4],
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
            b.load_priv(6U).load_priv(2U).scale_fp(fp_16).add().store_tmp(2U);
            b.load_priv(3U).one_minus().load_priv(4U).sub().load_priv(9U).mul()
                .load_priv(4U).load_priv(0U).mul().add().store_tmp(3U);
            emit_srs12_gpu_prog_rev(
                b, has_acc, eta,
                [](GpuPolyBuilder& gb) { gb.load_tmp(3U).load_priv(1U).mul(); },
                10U, 11U, 12U, 5U, 13U, 14U, 15);
            b.load_priv(0U).load_tmp(2U).add_fp(-fp_16).sub()
                .load_priv(3U).load_priv(4U).sub()
                .load_priv(7U).load_priv(8U).scale_fp(fp_16).add().add_fp(Fp::one()).mul()
                .add().horner_step(eta);
            b.load_priv(4U).const_fp(fp_131071).load_tmp(2U).sub().mul().horner_step(eta);
            b.load_priv(3U).load_tmp(2U).mul().horner_step(eta);
            b.load_priv(3U).load_priv(4U).mul().horner_step(eta);
            b.load_priv(4U).dup().one_minus().mul().horner_step(eta);
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            b.load_priv(2U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(13, "s3/swiglu_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, vd);
        release_vec(vd);
        v_tab_fp.reset();
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_planes != nullptr) gpu_planes->swiglu.reset();
#endif
        bind_u16(zout.end_refs[6], U16_SWI_X_LO, zout.endpoint);
        bind_u16(zout.end_refs[7], U16_SWI_SD0, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_SWI_SD1, zout.endpoint);
        bind_u16(zout.end_refs[10], U16_SWI_YLO, zout.endpoint);
        bind_u8(zout.end_refs[11], U8_SWI_YHI, zout.endpoint);
        bind_u12(zout.end_refs[12], U12_SWI_R, zout.endpoint);
        bind_u16(zout.end_refs[13], U16_SWI_D0, zout.endpoint);
        bind_u16(zout.end_refs[14], U16_SWI_D1, zout.endpoint);
        bind_u8(zout.end_refs[15], U8_SWI_D2, zout.endpoint);

        targets[FN_SWI_SILU] = {zout.endpoint, zout.end_refs[9]};
    }

    // ZC[15]: s4/attn_tri_pw (21 priv cols, 10 rels; raw_exp bridged via LogUp*!)
    {
        const ExtField eta = tr.squeeze_ext("s4/tri_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, Th, T};
        const std::array<PcsColRef, 21> priv = {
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
            mk_virt_ref("raw_exp", shp),
        };
        const std::array<PublicCol, 2> pub = {
            PublicCol::physical_index(shp, {1U}, "a_idx"),
            PublicCol::physical_index(shp, {2U}, "b_idx"),
        };
        std::vector<Fp> i_le_fp, mmax_lo_fp, mmax_hr_fp;
        AlignedFpBuffer raw_exp_tri_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t tht = static_cast<size_t>(Th) * T;
            const size_t atri = static_cast<size_t>(tier.B_attn) * tht;
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            const Fp* device = nullptr;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (gpu_planes != nullptr) device = gpu_planes->attn_tri.get();
#endif
            if (device == nullptr) {
                i_le_fp.assign(tht, Fp::zero());
                for (uint32_t a = 0; a < Th; ++a) {
                    Fp* row = i_le_fp.data() + static_cast<size_t>(a) * T;
                    for (uint32_t b = 0; b <= a; ++b) row[b] = Fp::one();
                }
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
                raw_exp_tri_fp = AlignedFpBuffer(atri, /*zero_init_parallel=*/false);
                Fp* raw_exp_dst = raw_exp_tri_fp.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.B_attn >= 4U)
#endif
                for (int64_t h_i = 0; h_i < static_cast<int64_t>(tier.B_attn); ++h_i) {
                    const uint32_t h = static_cast<uint32_t>(h_i);
                    for (uint32_t a = 0; a < Th; ++a) {
                        for (uint32_t b = 0; b < T; ++b) {
                            const bool is_le = (b <= a);
                            const uint32_t t_orig = is_le ? a : (T - 1U - a);
                            const uint32_t j_orig = is_le ? b : (T - 1U - b);
                            const size_t src_ij = (static_cast<size_t>(h) * T + t_orig) * T + j_orig;
                            const size_t dst_ab = (static_cast<size_t>(h) * Th + a) * T + b;
                            raw_exp_dst[dst_ab] = Fp::from_raw_unchecked(bus_opt->raw_exp[src_ij]);
                        }
                    }
                }
            }
            vd = {
                fp_plane(i_le_fp, device, 0ULL, tht),
                fp_plane(mmax_lo_fp, device, tht, hth),
                fp_plane(mmax_hr_fp, device, tht + hth, hth),
                get_u16_fp(U16_ATTN_DIN_L0), get_u8_fp(U8_ATTN_DIN_L1),
                get_u16_fp(U16_ATTN_DOUT_L0), get_u8_fp(U8_ATTN_DOUT_L1),
                get_u16_fp(U16_ATTN_SQK_L0), get_u16_fp(U16_ATTN_SQK_L1), get_u16_fp(U16_ATTN_SQK_L2),
                get_u16_fp(U16_ATTN_UIDX),
                get_u16_fp(U16_ATTN_DBIG_L0), get_u16_fp(U16_ATTN_DBIG_L1), get_u16_fp(U16_ATTN_DBIG_L2),
                fp_plane(raw_exp_tri_fp.span(), device, tht + 2ULL * hth, atri),
            };
        }
        PointwisePolyCallback poly;
        poly.degree = 3U;
        poly.priv_degree = 3U;
        poly.eval_ext = [eta, ext_one, ext_two, ext_16, fp_32, fp_47](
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
            const std::array<ExtField, 10> rels = {
                mwin * (ext_one - mwin),
                bbig * (ext_one - bbig),
                din - mwin * (p[5] - ext_one - diff_tj),
                dout - (ext_one - mwin) * (diff_tj - p[5]),
                (sqk + ExtField(fp_47)) - sqk_u,
                udiff - mwin * (mmax_tri - sqk),
                (ext_one - bbig) * (udiff - p[16]),
                bbig * p[16],
                dbig - bbig * (udiff - ext_16),
                p[4] - mwin * (ext_one - bbig) * p[20],
            };
            return horner_batch_ext(rels, eta);
        };
        if constexpr (IsProver) {
            const Fp fp_2 = Fp::from_raw_unchecked(2ULL);
            GpuPolyBuilder b;
            b.load_priv(6U).scale_fp(fp_2).add_fp(-Fp::one()).load_pub(0U).load_pub(1U).sub().mul().store_tmp(0U);
            b.load_priv(6U).load_priv(7U).mul().load_priv(6U).one_minus().load_priv(8U).mul().add().store_tmp(1U);
            b.load_priv(4U).load_priv(0U).load_priv(3U).one_minus().mul().load_priv(20U).mul().sub();
            b.load_priv(17U).load_priv(18U).scale_fp(fp_16).add().load_priv(19U).scale_fp(fp_32).add()
                .load_priv(3U).load_priv(2U).add_fp(-fp_16).mul().sub().horner_step(eta);
            b.load_priv(3U).load_priv(16U).mul().horner_step(eta);
            b.load_priv(3U).one_minus().load_priv(2U).load_priv(16U).sub().mul().horner_step(eta);
            b.load_priv(2U).load_priv(0U).load_tmp(1U).load_priv(1U).sub().mul().sub().horner_step(eta);
            b.load_priv(1U).add_fp(fp_47)
                .load_priv(13U).load_priv(14U).scale_fp(fp_16).add().load_priv(15U).scale_fp(fp_32).add()
                .sub().horner_step(eta);
            b.load_priv(11U).load_priv(12U).scale_fp(fp_16).add()
                .load_priv(0U).one_minus().load_tmp(0U).load_priv(5U).sub().mul().sub().horner_step(eta);
            b.load_priv(9U).load_priv(10U).scale_fp(fp_16).add()
                .load_priv(0U).load_priv(5U).add_fp(-Fp::one()).load_tmp(0U).sub().mul().sub().horner_step(eta);
            b.load_priv(3U).dup().one_minus().mul().horner_step(eta);
            b.load_priv(0U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(15, "s4/attn_tri_pw", ZeroCheckMode::POINTWISE, shp, priv, pub, poly, vd);
        release_vec(vd);
        release_vec(i_le_fp);
        release_vec(mmax_lo_fp);
        release_vec(mmax_hr_fp);
        raw_exp_tri_fp.reset();
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_planes != nullptr) gpu_planes->attn_tri.reset();
#endif
        const auto ax = split_axis_points(zout.endpoint, shp);
        {
            LinearForm l_ile;
            l_ile.add_hidden(zout.end_refs[6], ext_one);
            l_ile.add_const(-eval_i_le_mle(ax[1], ax[2]));
            add_claim_t1(std::move(l_ile));

            std::vector<ExtField> rt_lo = ax[1];
            rt_lo.push_back(ExtField::zero());
            const std::array<std::vector<ExtField>, 2> p_lo = {ax[0], rt_lo};
            LinearForm l_mlo;
            l_mlo.add_hidden(zout.end_refs[7], ext_one);
            l_mlo.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_lo), -ext_one);
            add_claim_t1(std::move(l_mlo));

            std::vector<ExtField> rt_hr = complement_point(ax[1]);
            rt_hr.push_back(ExtField::one());
            const std::array<std::vector<ExtField>, 2> p_hr = {ax[0], rt_hr};
            LinearForm l_mhr;
            l_mhr.add_hidden(zout.end_refs[8], ext_one);
            l_mhr.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_hr), -ext_one);
            add_claim_t1(std::move(l_mhr));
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

        targets[FN_ATTN_EXP_TRI] = {zout.endpoint, zout.end_refs[20]};
    }

    // ZC[16]: s4/attn_diag_pw (12 priv cols, 6 rels; raw_exp_d bridged via LogUp*!)
    {
        const ExtField eta = tr.squeeze_ext("s4/diag_eta");
        const std::vector<uint32_t> shp = {tier.B_attn, Th};
        const std::array<PcsColRef, 12> priv = {
            mk_ref("Sqk_d", 1, T1_ATTN_SQK_DIAG, shp),
            mk_ref("bbig_d", 1, T1_ATTN_BBIG_DIAG, shp),
            mk_ref("Ediag", 1, T1_ATTN_E_DIAG, shp),
            mk_virt_ref("mmax_hi", shp),
            mk_virt_ref("sqkd_l0", shp), mk_virt_ref("sqkd_l1", shp), mk_virt_ref("sqkd_l2", shp),
            mk_virt_ref("uidx_d", shp),
            mk_virt_ref("dbigd_l0", shp), mk_virt_ref("dbigd_l1", shp), mk_virt_ref("dbigd_l2", shp),
            mk_virt_ref("raw_exp_d", shp),
        };
        std::vector<Fp> mmax_hi_fp, raw_exp_d_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            const Fp* device = nullptr;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (gpu_planes != nullptr) device = gpu_planes->attn_diag.get();
#endif
            if (device == nullptr) {
                mmax_hi_fp.resize(hth);
                raw_exp_d_fp.resize(hth);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (hth >= 16384ULL)
#endif
                for (int64_t idx = 0; idx < static_cast<int64_t>(hth); ++idx) {
                    const size_t uidx = static_cast<size_t>(idx);
                    const uint32_t h = static_cast<uint32_t>(uidx / Th);
                    const uint32_t a = static_cast<uint32_t>(uidx - static_cast<size_t>(h) * Th);
                    const uint32_t t_orig = Th + a;
                    mmax_hi_fp[uidx] = Fp::from_signed(bus_opt->m_max[static_cast<size_t>(h) * T + t_orig]);
                    const size_t src_ij = (static_cast<size_t>(h) * T + t_orig) * T + t_orig;
                    raw_exp_d_fp[uidx] = Fp::from_raw_unchecked(bus_opt->raw_exp[src_ij]);
                }
            }
            vd = {
                fp_plane(mmax_hi_fp, device, 0ULL, hth),
                get_u16_fp(U16_ATTN_SQKD_L0), get_u16_fp(U16_ATTN_SQKD_L1), get_u16_fp(U16_ATTN_SQKD_L2),
                get_u16_fp(U16_ATTN_UIDX_D),
                get_u16_fp(U16_ATTN_DBIGD_L0), get_u16_fp(U16_ATTN_DBIGD_L1), get_u16_fp(U16_ATTN_DBIGD_L2),
                fp_plane(raw_exp_d_fp, device, hth, hth),
            };
        }
        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [eta, ext_one, ext_16, fp_32, fp_47](
                            const ExtField* p, const ExtField*) -> ExtField {
            const ExtField sqkd_u = p[4] + ext_16 * p[5] + ExtField(fp_32) * p[6];
            const ExtField u_d = p[3] - p[0];
            const ExtField db_d = p[8] + ext_16 * p[9] + ExtField(fp_32) * p[10];
            const std::array<ExtField, 6> rels = {
                p[1] * (ext_one - p[1]),
                (p[0] + ExtField(fp_47)) - sqkd_u,
                (ext_one - p[1]) * (u_d - p[7]),
                p[1] * p[7],
                db_d - p[1] * (u_d - ext_16),
                p[2] - (ext_one - p[1]) * p[11],
            };
            return horner_batch_ext(rels, eta);
        };
        if constexpr (IsProver) {
            GpuPolyBuilder b;
            b.load_priv(3U).load_priv(0U).sub().store_tmp(0U);
            b.load_priv(2U).load_priv(1U).one_minus().load_priv(11U).mul().sub();
            b.load_priv(8U).load_priv(9U).scale_fp(fp_16).add().load_priv(10U).scale_fp(fp_32).add()
                .load_priv(1U).load_tmp(0U).add_fp(-fp_16).mul().sub().horner_step(eta);
            b.load_priv(1U).load_priv(7U).mul().horner_step(eta);
            b.load_priv(1U).one_minus().load_tmp(0U).load_priv(7U).sub().mul().horner_step(eta);
            b.load_priv(0U).add_fp(fp_47)
                .load_priv(4U).load_priv(5U).scale_fp(fp_16).add().load_priv(6U).scale_fp(fp_32).add()
                .sub().horner_step(eta);
            b.load_priv(1U).dup().one_minus().mul().horner_step(eta);
            poly.gpu_prog = std::move(b).build();
        }
        const auto zout = run_zc(16, "s4/attn_diag_pw", ZeroCheckMode::POINTWISE, shp, priv, {}, poly, vd);
        release_vec(vd);
        release_vec(mmax_hi_fp);
        release_vec(raw_exp_d_fp);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_planes != nullptr) gpu_planes->attn_diag.reset();
#endif
        const auto ax = split_axis_points(zout.endpoint, shp);
        {
            std::vector<ExtField> rt_hi = ax[1];
            rt_hi.push_back(ExtField::one());
            const std::array<std::vector<ExtField>, 2> p_hi = {ax[0], rt_hi};
            LinearForm lf;
            lf.add_hidden(zout.end_refs[3], ext_one);
            lf.add_table_eval(1U, T1_ATTN_MMAX, join_axis_points(p_hi), -ext_one);
            add_claim_t1(std::move(lf));
        }
        bind_u16(zout.end_refs[4], U16_ATTN_SQKD_L0, zout.endpoint);
        bind_u16(zout.end_refs[5], U16_ATTN_SQKD_L1, zout.endpoint);
        bind_u16(zout.end_refs[6], U16_ATTN_SQKD_L2, zout.endpoint);
        bind_u16(zout.end_refs[7], U16_ATTN_UIDX_D, zout.endpoint);
        bind_u16(zout.end_refs[8], U16_ATTN_DBIGD_L0, zout.endpoint);
        bind_u16(zout.end_refs[9], U16_ATTN_DBIGD_L1, zout.endpoint);
        bind_u16(zout.end_refs[10], U16_ATTN_DBIGD_L2, zout.endpoint);

        targets[FN_ATTN_EXP_DIAG] = {zout.endpoint, zout.end_refs[11]};
    }

    return targets;
}

// ============================================================================
// 7. Round-1 & Round-2 Challenge Bundle + Tree 2 & Tree 3 Commitments
// ============================================================================

struct OnlineRoundChallenges {
    // Round 1 (squeezed AFTER Tree 1 root & pre-Tree-2 LogUp* ZCs are absorbed)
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
    ExtField beta_fn = ExtField::one();

    // Round 2 (squeezed AFTER Tree 2 root absorbed)
    std::vector<ExtField> tau_i;
    std::vector<ExtField> alpha_mm_k;

    std::array<ExtField, NUM_FN_SLICES> fn_betas() const noexcept {
        std::array<ExtField, NUM_FN_SLICES> out;
        ExtField p = ExtField::one();
        for (size_t i = 0; i < NUM_FN_SLICES; ++i) {
            out[i] = p;
            p *= beta_fn;
        }
        return out;
    }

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
        ch.beta_fn = squeeze_ext_nonzero_local(tr, "onl/r1/beta_fn");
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
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::GpuLinBarCache mm_bars;
#endif
};

Tree2And3BuildOutput build_and_commit_tree2_and_tree3(const StaticModelBundle& model,
                                                      const TokenizerSpec& tok,
                                                      const JointMasterTree& static_tree,
                                                      const JointMasterTree& tree1,
                                                      const BatchWitnessBus& bus,
                                                      std::span<const int32_t> z_logit_k_i32,
                                                      const OnlinePoolPlan& plan,
                                                      const JaggedTreeClaimSink& t1_sink,
                                                      const Tree1JaggedAliases& t1_aliases,
                                                      const std::array<FnEvalTarget, NUM_FN_SLICES>& fn_targets,
                                                      OnlineRoundChallenges& ch,
                                                      const Seed256& online_prf_seed,
                                                      ProverPcsSession& pcs,
                                                      Transcript& tr,
                                                      bool prefer_cuda,
                                                      BatchWitnessBus* disposable_bus_opt,
                                                      uint64_t cache_peak_vram,
                                                      [[maybe_unused]] size_t post_fold_workspace,
                                                      const detail::PoolsModelDescriptors& desc,
                                                      PoolsProfile* prof = nullptr) {
    const auto& tier = model.tier;
    const uint32_t D = tier.D;
    const uint32_t T = bus.T;
    const uint32_t K_pad = bus.K_pad;
    const uint32_t V_tok = tok.V_tok;

    // Derive domain-separated sub-seeds for Tree 2 & Tree 3 via BLAKE3-256 KDF
    const Seed256 seed2 = derive_online_tree_seed(online_prf_seed, "AZKP_ONL_TREE2_V2");
    const Seed256 seed3 = derive_online_tree_seed(online_prf_seed, "AZKP_ONL_TREE3_V2");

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

    // The tables are contiguous in this layout. First-touch only the gaps here;
    // each producer initializes its own table before the zero-copy commitment.
    const size_t t2_k_data = static_cast<size_t>(plan.tree2_layout.k_data);
    AlignedExtBuffer packed2(static_cast<size_t>(plan.tree2_layout.m_rows) * t2_k_data);
    auto t2_offset = [t2_k_data](const PackedTableEntry& e) {
        return static_cast<size_t>(e.row_start) * t2_k_data + static_cast<size_t>(e.col_start);
    };
    auto zero_gap = [&](size_t first, size_t last) {
        constexpr size_t kChunk = (2ULL << 20) / sizeof(ExtField);
        const size_t chunks = (last - first + kChunk - 1ULL) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (chunks > 1ULL)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(chunks); ++i) {
            const size_t off = first + static_cast<size_t>(i) * kChunk;
            const size_t count = std::min(kChunk, last - off);
            std::memset(static_cast<void*>(packed2.data() + off), 0, count * sizeof(ExtField));
        }
    };
    size_t filled_end = 0;
    for (const auto& e : plan.tree2_layout.tables) {
        const size_t off = t2_offset(e);
        ARCHZKP_CHECK(off >= filled_end && off + e.num_elems <= packed2.size());
        zero_gap(filled_end, off);
        filled_end = off + static_cast<size_t>(e.num_elems);
    }
    zero_gap(filled_end, packed2.size());
    auto t2_slot = [&](uint32_t tid) -> std::span<ExtField> {
        const auto& e = plan.tree2_layout.tables[tid];
        return packed2.span().subspan(t2_offset(e), static_cast<size_t>(e.num_elems));
    };

    std::vector<std::vector<ExtField>> t2(NUM_TREE2_TABLES);
    const auto t2_w_star_emb = t2_slot(T2_W_STAR_EMB);
    const auto t2_u_bar = t2_slot(T2_U_BAR);
    const auto t2_w_bar = t2_slot(T2_W_BAR);
    AlignedExtBuffer x_bar_tmp(static_cast<size_t>(tier.S_cap) * D, /*zero_init_parallel=*/true);

#if defined(ARCHZKP_CUDA_ENABLED)
    bool use_cuda = prefer_cuda && is_cuda_available() &&
                    cuda::cuda_pools_free_vram_bytes() >= (64ULL << 20U);
    cuda::GpuLinBarCache lin_bar_cache;
    using Codec = CompactFpRowSource::Codec;
    auto t1_device = [&](uint32_t tid, size_t count, Codec codec) -> std::shared_ptr<const void> {
        if (!use_cuda || tid >= plan.jagged_t1.slices.size()) return {};
        const auto& lay = tree1.layout();
        const size_t total = static_cast<size_t>(lay.m_rows) * lay.k_data;
        const auto& sl = plan.jagged_t1.slices[tid];
        if (sl.exact_elems != count || sl.start_offset > total || count > total - sl.start_offset) return {};
        if (codec == Codec::FP64 && tree1.device_data_fp() != nullptr) {
            // Dense device data is already kept alive by tree1.
            return {std::shared_ptr<void>{}, tree1.device_data_fp() + sl.start_offset};
        }
        const auto* source = tree1.compact_source();
        if (source == nullptr) return {};
        auto read = source->lock_device_segments_in_range(sl.start_offset, count);
        const auto segs = read.segments();
        if (segs.size() != 1U) return {};
        const auto& seg = segs.front();
        if (seg.codec != codec || seg.device_bytes == nullptr || seg.offset > sl.start_offset ||
            sl.start_offset - seg.offset > seg.count || count > seg.count - (sl.start_offset - seg.offset)) {
            return {};
        }
        const size_t width = CompactFpRowSource::bytes_per_element(codec);
        const auto* ptr = static_cast<const uint8_t*>(seg.device_bytes) +
            (sl.start_offset - seg.offset) * width;
        if (reinterpret_cast<uintptr_t>(ptr) % width != 0) return {};
        read.mark_cuda_work();
        return {seg.device_owner, ptr};
    };
    auto t1_dev_fp = [&](uint32_t tid, size_t count) {
        return std::static_pointer_cast<const Fp>(t1_device(tid, count, Codec::FP64));
    };
    auto t1_dev_i32 = [&](uint32_t tid, size_t count) {
        return std::static_pointer_cast<const int32_t>(t1_device(tid, count, Codec::I32_MOD_P));
    };
#else
    (void)tree1;
    const bool use_cuda = false;
#endif

    // Reuse cached first_op[r] and verified nonzero_w_block_ids from PoolsModelDescriptors.
    const std::vector<uint32_t>& first_op = desc.first_op;
#if defined(ARCHZKP_CUDA_ENABLED)
    const std::span<const uint32_t> nz_w_blocks =
        desc.has_nonzero_w_blocks ? std::span<const uint32_t>(desc.nonzero_w_block_ids)
                                  : std::span<const uint32_t>{};
#endif
    const auto& st_lay = static_tree.layout();
    const auto w_packed = model.w_packed_span();
    const size_t weight_cells = static_cast<size_t>(D) * D;
    const size_t w_need = static_cast<size_t>(tier.R_cap) * weight_cells;
    const size_t st_elems = static_cast<size_t>(st_lay.m_rows) * static_cast<size_t>(st_lay.k_data);
    const size_t w_off = [&] {
        if (ST_W >= st_lay.tables.size()) return st_elems;
        const auto& e = st_lay.tables[ST_W];
        if (e.num_elems != w_need || (e.col_start != 0ULL && e.num_rows != 1ULL)) return st_elems;
        return static_cast<size_t>(e.row_start) * static_cast<size_t>(st_lay.k_data) +
               static_cast<size_t>(e.col_start);
    }();
    const bool w_in_layout = w_off <= st_elems && w_need <= st_elems - w_off;
    const auto w_fp = w_in_layout ? static_tree.try_dense_fp_range(w_off, w_need) : std::span<const Fp>{};
    ARCHZKP_CHECK(!w_packed.empty() || w_in_layout);

    // Weight blocks are contiguous in ST_W. Read only a bounded stripe of a
    // compact source and skip all-used stripes when folding unused Tree 3 weights.
    auto with_host_weights = [&](bool only_unused, const auto& fold) {
        if (!w_packed.empty()) {
            fold(0ULL, tier.R_cap, [&](size_t i) {
                return Fp::from_signed(unpack_i24_3bytes(w_packed.data() + i * 3ULL));
            });
        } else if (!w_fp.empty()) {
            fold(0ULL, tier.R_cap, [&](size_t i) { return w_fp[i]; });
        } else {
            const size_t blocks_per_stripe = std::max<size_t>(1, (1ULL << 20U) / weight_cells);
            std::vector<Fp> stripe(std::min<size_t>(tier.R_cap, blocks_per_stripe) * weight_cells);
            for (size_t first = 0; first < tier.R_cap; first += blocks_per_stripe) {
                const size_t end = std::min<size_t>(tier.R_cap, first + blocks_per_stripe);
                const bool read = !only_unused ||
                    std::find(first_op.begin() + first, first_op.begin() + end, tier.I_mm) != first_op.begin() + end;
                const size_t off = first * weight_cells;
                if (read) {
                    static_tree.read_table_fp_range(ST_W, off,
                        std::span<Fp>(stripe).first((end - first) * weight_cells));
                }
                fold(first, end, [&](size_t i) {
                    ARCHZKP_CHECK(read);
                    return stripe[i - off];
                });
            }
        }
    };

    std::chrono::steady_clock::time_point af_w_t0{};
    if (prof != nullptr) af_w_t0 = std::chrono::steady_clock::now();
    bool did_gpu_w = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (use_cuda && static_cast<uint64_t>(tier.R_cap) * D >= 4096ULL) {
        const Fp* d_w = w_in_layout && static_tree.device_data_fp() != nullptr
            ? static_tree.device_data_fp() + w_off
            : nullptr;
        const auto* compact = static_tree.compact_source();
        if (w_in_layout && compact != nullptr && (w_packed.empty() || compact->has_device_segments())) {
            did_gpu_w = cuda::cuda_auth_fold_w_to_tree2(
                *compact, w_off, D, eq_emb_c, eq_mm_c, t2_w_star_emb, t2_w_bar, first_op, lin_bar_cache, nz_w_blocks);
        }
        if (!did_gpu_w && (d_w != nullptr || !w_packed.empty() || !w_fp.empty())) {
            did_gpu_w = cuda::cuda_try_auth_fold_w_to_tree2(
                d_w, w_packed, w_fp, D, eq_emb_c, eq_mm_c, t2_w_star_emb, t2_w_bar, first_op, lin_bar_cache, nz_w_blocks);
        }
    }
#else
    (void)cache_peak_vram;
#endif
    if (!did_gpu_w) {
        std::vector<uint8_t> nz_mask;
        if (desc.has_nonzero_w_blocks && desc.nonzero_w_block_ids.size() < tier.R_cap) {
            nz_mask.assign(tier.R_cap, 0U);
            for (uint32_t r : desc.nonzero_w_block_ids) nz_mask[r] = 1U;
        }
        with_host_weights(false, [&](size_t first, size_t end, const auto& weight) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (end - first >= 64U)
#endif
            for (int64_t r = static_cast<int64_t>(first); r < static_cast<int64_t>(end); ++r) {
                const size_t rd = static_cast<size_t>(r) * D;
                const uint32_t i = first_op[static_cast<size_t>(r)];
                if (!nz_mask.empty() && nz_mask[static_cast<size_t>(r)] == 0U) {
                    std::memset(static_cast<void*>(t2_w_star_emb.data() + rd), 0,
                                static_cast<size_t>(D) * sizeof(ExtField));
                    if (i != tier.I_mm) {
                        std::memset(static_cast<void*>(t2_w_bar.data() + static_cast<size_t>(i) * D), 0,
                                    static_cast<size_t>(D) * sizeof(ExtField));
                    }
                    continue;
                }
                for (uint32_t k = 0; k < D; ++k) {
                    const size_t rkd = (rd + k) * D;
                    ExtField emb = ExtField::zero();
                    ExtField mm = ExtField::zero();
                    for (uint32_t c = 0; c < D; ++c) {
                        const Fp w = weight(rkd + c);
                        if (w.v != 0ULL) {
                            emb += eq_emb_c[c] * w;
                            if (i != tier.I_mm) mm += eq_mm_c[c] * w;
                        }
                    }
                    t2_w_star_emb[rd + k] = emb;
                    if (i != tier.I_mm) t2_w_bar[static_cast<size_t>(i) * D + k] = mm;
                }
            }
        });
    }
    if (prof != nullptr) {
        prof->auth_fold_w_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - af_w_t0).count();
    }
#if defined(ARCHZKP_CUDA_ENABLED)
    if (post_fold_workspace != 0 && cuda::cuda_pools_free_vram_bytes() < post_fold_workspace) {
        cuda::cuda_pools_release_device_scratch();
        cuda::cuda_iop_release_device_scratch();
        if (cuda::cuda_pools_free_vram_bytes() < post_fold_workspace) {
            const_cast<JointMasterTree&>(static_tree).release_compact_device_cache();
        }
        use_cuda = cuda::cuda_pools_free_vram_bytes() >= (64ULL << 20U);
    }
#endif
    std::chrono::steady_clock::time_point af_xo_t0{}, af_sub_t0{};
    if (prof != nullptr) {
        af_xo_t0 = std::chrono::steady_clock::now();
        af_sub_t0 = af_xo_t0;
    }
    {
        bool did_y_emb = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda && bus.Y_emb.size() >= 16384ULL) {
            if (const auto d_p = t1_dev_i32(T1_Y_EMB, bus.Y_emb.size())) {
                t2[T2_Y_STAR_EMB].assign(static_cast<size_t>(tier.B_emb_max) * T, ExtField::zero());
                cuda::cuda_auth_fold_dev_i32_c(d_p.get(), tier.B_emb_max, T, D, eq_emb_c,
                                               t2[T2_Y_STAR_EMB], desc.active_emb_ids);
                did_y_emb = true;
            } else if (const auto d_fp = t1_dev_fp(T1_Y_EMB, bus.Y_emb.size())) {
                t2[T2_Y_STAR_EMB].assign(static_cast<size_t>(tier.B_emb_max) * T, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_c(d_fp.get(), tier.B_emb_max, T, D, eq_emb_c,
                                              t2[T2_Y_STAR_EMB], desc.active_emb_ids);
                did_y_emb = true;
            }
        }
#endif
        if (!did_y_emb) {
            t2[T2_Y_STAR_EMB] = fold_i32_c(bus.Y_emb, tier.B_emb_max, T, D, eq_emb_c, prefer_cuda);
        }
    }

    t2[T2_Z_LOGIT_K_FOLD].assign(K_pad, ExtField::zero());
    {
        const uint32_t l_D = log2_exact_u64(D);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (K_pad >= 4U)
#endif
        for (int64_t k_i = 0; k_i < static_cast<int64_t>(K_pad); ++k_i) {
            const uint32_t k = static_cast<uint32_t>(k_i);
            const int32_t* z_row = z_logit_k_i32.data() + static_cast<size_t>(k) * V_tok;
            ExtField acc_k = ExtField::zero();
            for (uint32_t b = 0; b < tok.B_V; ++b) {
                const uint32_t v_base = b << l_D;
                if (v_base >= V_tok) break;
                const uint32_t c_lim = std::min<uint32_t>(D, V_tok - v_base);
                ExtField acc_b = ExtField::zero();
                for (uint32_t c = 0; c < c_lim; ++c) {
                    const int32_t zv = z_row[v_base + c];
                    if (zv != 0) acc_b += eq_lc[c] * Fp::from_signed(zv);
                }
                acc_k += eq_bv[b] * acc_b;
            }
            t2[T2_Z_LOGIT_K_FOLD][k] = acc_k;
        }
    }
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_other_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }

    // X_logit_t_fold[t] = sum_{v=0}^{V_tok - 1} eq(alpha_bv, v/D) * eq(alpha_lc, v%D) * X[S_cap - B_V + v/D, t, v%D]
    t2[T2_X_LOGIT_T_FOLD].assign(T, ExtField::zero());
    {
        const uint32_t s_base = tier.S_cap - tok.B_V;
        bool did_gpu_x_logit = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t x_sub_off = static_cast<size_t>(s_base) * T * D;
        const size_t x_sub_len = static_cast<size_t>(tok.B_V) * T * D;
        if (use_cuda && x_sub_len >= 16384ULL) {
            if (const auto d_x_fp = t1_dev_fp(T1_X, bus.X.size())) {
                did_gpu_x_logit = cuda::cuda_auth_fold_x_logit_t_dev_fp(
                    d_x_fp.get() + x_sub_off, tok.B_V, T, D, V_tok, eq_bv, eq_lc, t2[T2_X_LOGIT_T_FOLD]);
            } else if (const auto d_x_i32 = t1_dev_i32(T1_X, bus.X.size())) {
                did_gpu_x_logit = cuda::cuda_auth_fold_x_logit_t_dev_i32(
                    d_x_i32.get() + x_sub_off, tok.B_V, T, D, V_tok, eq_bv, eq_lc, t2[T2_X_LOGIT_T_FOLD]);
            }
            if (!did_gpu_x_logit) {
                did_gpu_x_logit = cuda::cuda_auth_fold_x_logit_t(
                    std::span<const int32_t>(bus.X.data() + x_sub_off, x_sub_len),
                    tok.B_V, T, D, V_tok, eq_bv, eq_lc, t2[T2_X_LOGIT_T_FOLD]);
            }
        }
#endif
        if (!did_gpu_x_logit) {
            const uint32_t l_D = log2_exact_u64(D);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (T >= 4U)
#endif
            for (int64_t t_i = 0; t_i < static_cast<int64_t>(T); ++t_i) {
                const uint32_t t = static_cast<uint32_t>(t_i);
                ExtField acc_t = ExtField::zero();
                for (uint32_t b = 0; b < tok.B_V; ++b) {
                    const uint32_t v_base = b << l_D;
                    if (v_base >= V_tok) break;
                    const uint32_t c_lim = std::min<uint32_t>(D, V_tok - v_base);
                    const int32_t* x_row = bus.X.data() + (static_cast<size_t>(s_base + b) * T + t) * D;
                    ExtField acc_b = ExtField::zero();
                    for (uint32_t c = 0; c < c_lim; ++c) {
                        if (x_row[c] != 0) acc_b += eq_lc[c] * Fp::from_signed(x_row[c]);
                    }
                    acc_t += eq_bv[b] * acc_b;
                }
                t2[T2_X_LOGIT_T_FOLD][t] = acc_t;
            }
        }
    }

    // Helper: zero-H2D 2-axis fold directly over HBM-resident Tree-1 Fp slice when available.
    auto fold_t1_bc_i64 = [&](uint32_t tid, std::span<const int64_t> host_src,
                              uint32_t A, uint32_t B, uint32_t C,
                              std::span<const ExtField> eq_b, std::span<const ExtField> eq_c,
                              std::span<const uint32_t> active_ids = {}) -> std::vector<ExtField> {
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t n_tot = static_cast<size_t>(A) * B * C;
        if (n_tot >= 16384ULL) {
            if (const auto d_p = t1_dev_fp(tid, n_tot)) {
                std::vector<ExtField> out_v(A, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_bc(d_p.get(), A, B, C, eq_b, eq_c, out_v, active_ids);
                return out_v;
            }
        }
#else
        (void)tid;
        (void)active_ids;
#endif
        return fold_i64_bc(host_src, A, B, C, eq_b, eq_c, prefer_cuda);
    };

    // Step 2 LinearPool Round-1 tables
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_x_logit_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }
    t2[T2_A_ACC] = fold_t1_bc_i64(T1_ACC_LIN, bus.Acc_lin, tier.N_lin, T, D, eq_mm_t, eq_mm_c, desc.active_lin_ids);
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->Acc_lin);
    }
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_acc_lin_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }
    if (use_cuda && bus.X.size() >= 16384ULL) {
#if defined(ARCHZKP_CUDA_ENABLED)
        if (const auto d_x = t1_dev_fp(T1_X, bus.X.size())) {
            cuda::cuda_auth_fold_x_bar_dev_fp_b(
                d_x.get(), tier.S_cap, T, D, eq_mm_t, x_bar_tmp.span(), &lin_bar_cache, desc.active_drawer_ids);
        } else if (const auto d_x = t1_dev_i32(T1_X, bus.X.size())) {
            cuda::cuda_auth_fold_x_bar_dev_i32_b(
                d_x.get(), tier.S_cap, T, D, eq_mm_t, x_bar_tmp.span(), &lin_bar_cache, desc.active_drawer_ids);
        } else {
            cuda::cuda_auth_fold_x_bar_b(
                bus.X, tier.S_cap, T, D, eq_mm_t, x_bar_tmp.span(), &lin_bar_cache, desc.active_drawer_ids);
        }
#endif
    } else {
        const size_t n_act = desc.active_drawer_ids.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_act >= 32U)
#endif
        for (int64_t idx = 0; idx < static_cast<int64_t>(n_act); ++idx) {
            const uint32_t a = desc.active_drawer_ids[static_cast<size_t>(idx)];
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
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_x_bar_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }

    // Overlap GPU T2_P_MM computation with CPU U_BAR / W_BAR / G_SLOT gather!
    t2[T2_P_MM].assign(tier.I_mm, ExtField::zero());
    t2[T2_G_SLOT].resize(tier.I_mm);
    bool did_gpu_pmm = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::GpuLinPmmAsyncState pmm_async;
    if (use_cuda && tier.I_mm >= 256U && lin_bar_cache.has_x_bar() && lin_bar_cache.has_w_bar()) {
        did_gpu_pmm = cuda::cuda_compute_lin_p_mm_from_cache_begin(
            lin_bar_cache, tier.I_mm, D, model.src_X, model.wid, t2[T2_P_MM], pmm_async, desc.active_mm_ids);
    }
#endif

    // Gather U_BAR, fill repeated weight rows, and populate G_SLOT in one fused OpenMP pass!
    {
        const size_t row_bytes = static_cast<size_t>(D) * sizeof(ExtField);
        const bool x0_zero = std::all_of(
            x_bar_tmp.data(), x_bar_tmp.data() + D, [](const ExtField& e) { return e.is_zero(); });
        const bool w0_zero = (first_op[0] < tier.I_mm) && std::all_of(
            t2_w_bar.data() + static_cast<size_t>(first_op[0]) * D,
            t2_w_bar.data() + static_cast<size_t>(first_op[0] + 1U) * D,
            [](const ExtField& e) { return e.is_zero(); });
        ExtField* __restrict__ u_bar_ptr = t2_u_bar.data();
        ExtField* __restrict__ w_bar_ptr = t2_w_bar.data();
        const ExtField* __restrict__ x_bar_ptr = x_bar_tmp.data();
        ExtField* __restrict__ g_slot_ptr = t2[T2_G_SLOT].data();
        const uint32_t* __restrict__ src_x_ptr = model.src_X.data();
        const uint32_t* __restrict__ wid_ptr = model.wid.data();
        const uint32_t* __restrict__ acc_slot_ptr = model.acc_slot.data();
        const uint32_t* __restrict__ first_op_ptr = first_op.data();
        const ExtField* __restrict__ eq_rho_ptr = eq_rho_u.data();
        const size_t imm_n = static_cast<size_t>(tier.I_mm);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(imm_n); ++i) {
            const size_t ui = static_cast<size_t>(i);
#if defined(__GNUC__) || defined(__clang__)
            if (ui + 2ULL < imm_n) {
                const uint32_t next_sx = src_x_ptr[ui + 2ULL];
                if (next_sx != 0U) {
                    __builtin_prefetch(x_bar_ptr + static_cast<size_t>(next_sx) * D, 0, 1);
                }
            }
#endif
            g_slot_ptr[ui] = eq_rho_ptr[acc_slot_ptr[ui]];
            const uint32_t sx = src_x_ptr[ui];
            if (sx == 0U && x0_zero) {
                std::memset(static_cast<void*>(u_bar_ptr + ui * D), 0, row_bytes);
            } else {
                std::memcpy(static_cast<void*>(u_bar_ptr + ui * D),
                            static_cast<const void*>(x_bar_ptr + static_cast<size_t>(sx) * D), row_bytes);
            }
            const uint32_t w_id = wid_ptr[ui];
            const uint32_t first = first_op_ptr[w_id];
            if (ui != first) {
                if (w_id == 0U && w0_zero) {
                    std::memset(static_cast<void*>(w_bar_ptr + ui * D), 0, row_bytes);
                } else {
                    std::memcpy(static_cast<void*>(w_bar_ptr + ui * D),
                                static_cast<const void*>(w_bar_ptr + static_cast<size_t>(first) * D), row_bytes);
                }
            }
        }
    }

#if defined(ARCHZKP_CUDA_ENABLED)
    if (did_gpu_pmm) {
        cuda::cuda_compute_lin_p_mm_from_cache_end(pmm_async);
    }
#endif
    if (!did_gpu_pmm) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (tier.I_mm >= 1024U)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(tier.I_mm); ++i) {
            const size_t ui = static_cast<size_t>(i);
            if (model.is_real_mm[ui] == 0U) continue;
            const ExtField* ub = t2_u_bar.data() + ui * D;
            const ExtField* wb = t2_w_bar.data() + ui * D;
            ExtField dot = ExtField::zero();
            for (uint32_t k = 0; k < D; ++k) dot += ub[k] * wb[k];
            t2[T2_P_MM][ui] = dot;
        }
    }

    // Tree 3 can use the device fold in place of the host x_bar.
#if defined(ARCHZKP_CUDA_ENABLED)
    if (lin_bar_cache.has_x_bar()) x_bar_tmp.reset();
#endif

    // Step 3 RMSNorm Round-1 tables
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_gather_pmm_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }
    t2[T2_SP_BAR] = fold_u64_b(bus.sigma_part, tier.B_norm, T, eq_norm_t);
    t2[T2_SIG_BAR] = fold_u64_b(bus.Sigma_grp, tier.G_norm, T, eq_norm_t);
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->sigma_part);
        release_vec(disposable_bus_opt->Sigma_grp);
    }
    t2[T2_G_GRP].resize(tier.B_norm);
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        t2[T2_G_GRP][u] = eq_rho_g[model.grp_id[u]];
    }

    // Step 4 Attention Round-1 tables (zero-H2D from HBM-resident Tree 1 + active heads only!)
    {
        bool did_a_attn = false;
        bool did_v_attn = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t attn_elems = static_cast<size_t>(tier.B_attn) * T * D;
        if (use_cuda && attn_elems >= 16384ULL) {
            if (const auto d_a = t1_dev_fp(T1_ACC_ATTN, attn_elems)) {
                t2[T2_A_STAR_ATTN].assign(static_cast<size_t>(tier.B_attn) * T, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_c(
                    d_a.get(), tier.B_attn, T, D, eq_av_c, t2[T2_A_STAR_ATTN], desc.active_attn_ids);
                did_a_attn = true;
            }
            if (const auto d_v = t1_dev_i32(T1_V_ATTN, attn_elems)) {
                t2[T2_V_STAR_ATTN].assign(static_cast<size_t>(tier.B_attn) * T, ExtField::zero());
                cuda::cuda_auth_fold_dev_i32_c(
                    d_v.get(), tier.B_attn, T, D, eq_av_c, t2[T2_V_STAR_ATTN], desc.active_attn_ids);
                did_v_attn = true;
            } else if (const auto d_v = t1_dev_fp(T1_V_ATTN, attn_elems)) {
                t2[T2_V_STAR_ATTN].assign(static_cast<size_t>(tier.B_attn) * T, ExtField::zero());
                cuda::cuda_auth_fold_dev_fp_c(
                    d_v.get(), tier.B_attn, T, D, eq_av_c, t2[T2_V_STAR_ATTN], desc.active_attn_ids);
                did_v_attn = true;
            }
        }
#endif
        if (!did_a_attn) {
            t2[T2_A_STAR_ATTN] = fold_i64_c(bus.Acc_attn, tier.B_attn, T, D, eq_av_c, prefer_cuda);
        }
        if (disposable_bus_opt != nullptr) {
            release_vec(disposable_bus_opt->Acc_attn);
        }
        if (!did_v_attn) {
            t2[T2_V_STAR_ATTN] = fold_i32_c(bus.V_attn, tier.B_attn, T, D, eq_av_c, prefer_cuda);
        }
    }
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_other_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        af_sub_t0 = now_t;
    }

    // Step 5 BusWiring 1D fingerprints (single-sync batched GPU over HBM-resident Tree 1 + active-slot-only!)
    {
        struct PendingHostFold {
            uint32_t t2_id;
            std::span<const int32_t> host_src;
            uint32_t A;
            std::span<const uint32_t> active_ids;
        };
        std::vector<PendingHostFold> host_folds;
        host_folds.reserve(10U);
#if defined(ARCHZKP_CUDA_ENABLED)
        std::vector<cuda::BusWiringDevFoldTask> dev_tasks;
        std::vector<std::shared_ptr<const void>> dev_owners;
        dev_tasks.reserve(10U);
        dev_owners.reserve(10U);
#endif
        auto schedule_t1_bus = [&](uint32_t t2_id, uint32_t t1_id, std::span<const int32_t> host_src,
                                   uint32_t A, std::span<const uint32_t> active_ids) {
#if defined(ARCHZKP_CUDA_ENABLED)
            const size_t n_tot = static_cast<size_t>(A) * T * D;
            if (use_cuda && n_tot >= 16384ULL) {
                if (auto d_p = t1_dev_fp(t1_id, n_tot)) {
                    t2[t2_id].assign(A, ExtField::zero());
                    dev_tasks.push_back({d_p.get(), true, A, active_ids, t2[t2_id]});
                    dev_owners.push_back(std::move(d_p));
                    return;
                }
                if (auto d_p = t1_dev_i32(t1_id, n_tot)) {
                    t2[t2_id].assign(A, ExtField::zero());
                    dev_tasks.push_back({d_p.get(), false, A, active_ids, t2[t2_id]});
                    dev_owners.push_back(std::move(d_p));
                    return;
                }
            }
#else
            (void)t1_id;
#endif
            host_folds.push_back({t2_id, host_src, A, active_ids});
        };

        schedule_t1_bus(T2_D_BUS, T1_X, bus.X, tier.S_cap, desc.active_drawer_ids);
        if (!bus.derive_linear_from_acc_and_x) {
            schedule_t1_bus(T2_RD_RES_LIN, T1_RES_LIN, bus.Res_lin, tier.N_lin, desc.active_lin_ids);
        }
        schedule_t1_bus(T2_RD_U_NORM, T1_U_NORM, bus.U_norm, tier.B_norm, desc.active_norm_ids);
        schedule_t1_bus(T2_RD_U_ROPE, T1_U_ROPE, bus.U_rope, tier.B_rope, desc.active_rope_ids);
        schedule_t1_bus(T2_RD_U_GATE, T1_U_GATE, bus.U_gate, tier.B_swiglu, desc.active_swiglu_ids);
        schedule_t1_bus(T2_RD_V_UP, T1_V_UP, bus.V_up, tier.B_swiglu, desc.active_swiglu_ids);
        schedule_t1_bus(T2_RD_Q_ATTN, T1_Q_ATTN, bus.Q_attn, tier.B_attn, desc.active_attn_ids);
        schedule_t1_bus(T2_RD_K_ATTN, T1_K_ATTN, bus.K_attn, tier.B_attn, desc.active_attn_ids);
        schedule_t1_bus(T2_RD_V_ATTN, T1_V_ATTN, bus.V_attn, tier.B_attn, desc.active_attn_ids);
        schedule_t1_bus(T2_WR_Y_EMB, T1_Y_EMB, bus.Y_emb, tier.B_emb_max, desc.active_emb_ids);

#if defined(ARCHZKP_CUDA_ENABLED)
        if (!dev_tasks.empty()) {
            cuda::cuda_auth_fold_bus_wiring_dev_batch(dev_tasks, T, D, eq_zeta_t, eq_zeta_c);
        }
#endif
        for (const auto& hf : host_folds) {
            t2[hf.t2_id] = fold_i32_bc(hf.host_src, hf.A, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, hf.active_ids);
        }
        if (bus.derive_linear_from_acc_and_x) {
            t2[T2_RD_RES_LIN].resize(tier.N_lin);
            t2[T2_WR_Y_LIN].resize(tier.N_lin);
            for (uint32_t u = 0; u < tier.N_lin; ++u) {
                t2[T2_RD_RES_LIN][u] = t2[T2_D_BUS][model.src_res[u]];
                t2[T2_WR_Y_LIN][u] = model.is_real_lin[u] == 1U
                    ? t2[T2_D_BUS][model.dst_lin[u]]
                    : ExtField::zero();
            }
        } else {
            t2[T2_WR_Y_LIN] = fold_i32_bc(bus.Y_lin, tier.N_lin, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, desc.active_lin_ids);
        }
        t2[T2_WR_Y_NORM] = fold_i32_bc(bus.Y_norm, tier.B_norm, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, desc.active_norm_ids);
        t2[T2_WR_Y_ROPE] = fold_i32_bc(bus.Y_rope, tier.B_rope, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, desc.active_rope_ids);
        t2[T2_WR_Y_SWIGLU] = fold_i32_bc(bus.Y_swiglu, tier.B_swiglu, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, desc.active_swiglu_ids);
        t2[T2_WR_O_ATTN] = fold_i32_bc(bus.O_attn, tier.B_attn, T, D, eq_zeta_t, eq_zeta_c, prefer_cuda, desc.active_attn_ids);
    }
    if (prof != nullptr) {
        const auto now_t = std::chrono::steady_clock::now();
        prof->af_bus_wiring_ms += std::chrono::duration<double, std::milli>(now_t - af_sub_t0).count();
        prof->auth_fold_x_and_other_ms += std::chrono::duration<double, std::milli>(now_t - af_xo_t0).count();
    }

    // Release all consumed bus buffers BEFORE LogUp* pushforward & Tree 2 PCS commit (-10..35 GiB Host RAM!)
    if (disposable_bus_opt != nullptr) {
        std::chrono::steady_clock::time_point br0{};
        if (prof != nullptr) br0 = std::chrono::steady_clock::now();
        release_vec(disposable_bus_opt->Res_lin);
        release_vec(disposable_bus_opt->U_norm);
        release_vec(disposable_bus_opt->U_rope);
        release_vec(disposable_bus_opt->U_gate);
        release_vec(disposable_bus_opt->V_up);
        release_vec(disposable_bus_opt->Q_attn);
        release_vec(disposable_bus_opt->V_attn);
        release_vec(disposable_bus_opt->Y_emb);
        release_vec(disposable_bus_opt->Y_lin);
        release_vec(disposable_bus_opt->Y_norm);
        release_vec(disposable_bus_opt->Y_rope);
        release_vec(disposable_bus_opt->Y_swiglu);
        release_vec(disposable_bus_opt->O_attn);
        if (host_memory_tight_for_trim(T)) {
#if defined(__linux__)
            detail::HugepageExtentPool::instance().trim_free_extents();
#endif
            trim_host_heap();
        }
        if (prof != nullptr) {
            prof->bus_release_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - br0).count();
        }
    }

    // II.4 LogUp* pushforward multiplicity column T2_M_FN_PUSH over T_fn.
    {
        std::chrono::steady_clock::time_point lp0{};
        if (prof != nullptr) lp0 = std::chrono::steady_clock::now();
        const auto fn_betas = ch.fn_betas();
        const std::array<uint32_t, NUM_FN_SLICES> tables = {
            t1_aliases.swi_xlo, t1_aliases.rope_phi, t1_aliases.rope_phi,
            t1_aliases.attn_uidx, t1_aliases.attn_uidx_d,
        };
        const std::array<uint32_t, NUM_FN_SLICES> shifts = {
            0U, T_FN_COS_OFFSET, T_FN_SIN_OFFSET, T_FN_EXP18_OFFSET, T_FN_EXP18_OFFSET,
        };
        const Fp swi_hi_scale = Fp::from_raw_unchecked(65536ULL);
        auto& out_push = t2[T2_M_FN_PUSH];
        if (!tree1.has_compact_source()) {
            std::array<LogUpStarPushforwardInput, NUM_FN_SLICES> inputs{};
            for (size_t i = 0; i < inputs.size(); ++i) {
                inputs[i] = {t1_sink.raw_slice_fp(tables[i]), Fp::one(), Fp::from_raw_unchecked(shifts[i]),
                             {}, Fp::zero(), fn_targets[i].eval_point, fn_betas[i]};
            }
            inputs[FN_SWI_SILU].idx2_fp = t1_sink.raw_slice_fp(T1_SWI_X_HI);
            inputs[FN_SWI_SILU].scale2 = swi_hi_scale;
            out_push = compute_logup_star_pushforward(T_FN_TOTAL_SIZE, inputs, prefer_cuda);
        } else {
            std::array<std::vector<ExtField>, NUM_FN_SLICES> eq_lo, eq_hi;
            std::array<CompactFpRange, NUM_FN_SLICES> idx_lo, idx_hi{};
            for (size_t i = 0; i < tables.size(); ++i) {
                const std::span<const ExtField> point = fn_targets[i].eval_point;
                const uint32_t ell = static_cast<uint32_t>(point.size());
                idx_lo[i] = t1_sink.compact_slice_fp(tables[i], ell);
                ARCHZKP_CHECK(idx_lo[i].source != nullptr && idx_lo[i].row_elems == 0);
                eq_lo[i] = build_eq_table_local(point.first(ell / 2U));
                eq_hi[i] = build_eq_table_local(point.subspan(ell / 2U));
            }
            idx_hi[FN_SWI_SILU] = t1_sink.compact_slice_fp(
                T1_SWI_X_HI, static_cast<uint32_t>(fn_targets[FN_SWI_SILU].eval_point.size()));
            ARCHZKP_CHECK(idx_hi[FN_SWI_SILU].source != nullptr &&
                          idx_hi[FN_SWI_SILU].elem_count == idx_lo[FN_SWI_SILU].elem_count);
            out_push.resize(T_FN_TOTAL_SIZE, ExtField::zero());
            bool did_gpu_push = false;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (use_cuda) {
                std::array<cuda::GpuLogUpStarPushInput, NUM_FN_SLICES> inputs{};
                for (size_t i = 0; i < inputs.size(); ++i) {
                    inputs[i].shift = Fp::from_raw_unchecked(shifts[i]);
                    inputs[i].eq_lo = eq_lo[i];
                    inputs[i].eq_hi = eq_hi[i];
                    inputs[i].beta = fn_betas[i];
                }
                inputs[FN_SWI_SILU].scale2 = swi_hi_scale;
                did_gpu_push = cuda::cuda_logup_star_accumulate_compact_pushforward(inputs, idx_lo, idx_hi, out_push);
            }
#endif
            if (!did_gpu_push) {
                constexpr size_t kStripe = 1ULL << 18U;
                std::vector<Fp> lo_stripe, hi_stripe;
                for (size_t i = 0; i < tables.size(); ++i) {
                    const size_t lo_mask = eq_lo[i].size() - 1ULL;
                    const uint32_t lo_bits = log2_exact_u64(eq_lo[i].size());
                    for (size_t off = 0; off < idx_lo[i].elem_count; off += kStripe) {
                        const size_t count = std::min(kStripe, idx_lo[i].elem_count - off);
                        const auto lo = tree1_host_slice(t1_sink, tables[i], off, count, lo_stripe);
                        const auto hi = i == FN_SWI_SILU
                            ? tree1_host_slice(t1_sink, T1_SWI_X_HI, off, count, hi_stripe) : std::span<const Fp>{};
                        for (size_t j = 0; j < count; ++j) {
                            Fp bin = lo[j] + Fp::from_raw_unchecked(shifts[i]);
                            if (!hi.empty()) bin += swi_hi_scale * hi[j];
                            ARCHZKP_CHECK(bin.v < out_push.size());
                            const size_t k = off + j;
                            out_push[bin.v] += fn_betas[i] * (eq_lo[i][k & lo_mask] * eq_hi[i][k >> lo_bits]);
                        }
                    }
                }
            }
        }
        if (prof != nullptr) {
            prof->logup_star_push_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - lp0).count();
        }
    }

    Tree2And3BuildOutput out;
    {
        std::chrono::steady_clock::time_point t2c0{};
        if (prof != nullptr) t2c0 = std::chrono::steady_clock::now();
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
        if (prof != nullptr) {
            prof->tree2_commit_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t2c0).count();
        }
    }

    // Register & absorb Tree 2 BEFORE squeezing Round-2 challenges (tau_i, alpha_mm_k)!
    const uint32_t tid2 = pcs.register_tree(&out.tree2, &tr);
    ARCHZKP_CHECK(tid2 == 2U);
    ch.squeeze_round2(tier, tr);

    // Build Tree 3 by contracting the drawer- and weight-indexed folds over k.
    //   T3_X_TILDE[s]  == sum_k eq_mm_k[k] * x_bar[s, k]
    //   T3_WB_TILDE[r] == sum_k eq_mm_k[k] * w_bar_by_weight[r, k]
    //   T3_U_TILDE[i]  == T3_X_TILDE[src_X[i]]
    //   T3_W_TILDE[i]  == T3_WB_TILDE[wid[i]]
    std::chrono::steady_clock::time_point t3f0{};
    if (prof != nullptr) t3f0 = std::chrono::steady_clock::now();
    const auto eq_mm_k = build_eq_table_local(ch.alpha_mm_k);
    std::vector<std::vector<ExtField>> t3(NUM_TREE3_TABLES);
    t3[T3_X_TILDE].resize(tier.S_cap);
    t3[T3_WB_TILDE].resize(tier.R_cap);

    bool did_gpu_x_tilde = false;
    bool did_gpu_wb_tilde = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (use_cuda && lin_bar_cache.has_x_bar() && lin_bar_cache.has_w_bar()) {
        const bool ok = cuda::cuda_fold_tree3_from_cache(
            lin_bar_cache, tier.S_cap, tier.R_cap, D, eq_mm_k,
            t3[T3_X_TILDE], t3[T3_WB_TILDE], desc.active_drawer_ids, nz_w_blocks);
        did_gpu_x_tilde = ok;
        did_gpu_wb_tilde = ok;
    } else {
        if (use_cuda && lin_bar_cache.has_x_bar()) {
            did_gpu_x_tilde = cuda::cuda_fold_x_tilde_from_cache(
                lin_bar_cache, tier.S_cap, D, eq_mm_k, t3[T3_X_TILDE], desc.active_drawer_ids);
        }
        if (use_cuda && lin_bar_cache.has_w_bar()) {
            did_gpu_wb_tilde = cuda::cuda_fold_wb_tilde_from_cache(
                lin_bar_cache, tier.R_cap, D, eq_mm_k, t3[T3_WB_TILDE], nz_w_blocks);
        }
    }
    const bool carry_mm_bars = out.tree2.device_data_ext() == nullptr &&
                               lin_bar_cache.has_x_bar() && lin_bar_cache.has_w_bar();
    if (!carry_mm_bars) lin_bar_cache.release();
#endif
    if (!did_gpu_x_tilde) {
        if (!x_bar_tmp.empty()) {
            t3[T3_X_TILDE] = fold_ext_b(x_bar_tmp.span(), tier.S_cap, D, eq_mm_k, prefer_cuda);
        } else {
            t3[T3_X_TILDE] = fold_i32_bc(bus.X, tier.S_cap, T, D, eq_mm_t, eq_mm_k, prefer_cuda);
        }
    }
    x_bar_tmp.reset();

    if (!did_gpu_wb_tilde) {
        const ExtField* weight_bars = t2_table_ptr_ext(out.tree2, T2_W_BAR);
        with_host_weights(true, [&](size_t first, size_t end, const auto& weight) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (end - first >= 64U)
#endif
            for (int64_t r = static_cast<int64_t>(first); r < static_cast<int64_t>(end); ++r) {
                const size_t row = static_cast<size_t>(r);
                const uint32_t i = first_op[row];
                ExtField acc = ExtField::zero();
                if (i != tier.I_mm) {
                    const auto* w = weight_bars + static_cast<size_t>(i) * D;
                    for (uint32_t k = 0; k < D; ++k) acc += eq_mm_k[k] * w[k];
                } else {
                    // Weights without an operation still contribute to Tree 3.
                    for (uint32_t k = 0; k < D; ++k) {
                        const size_t rkd = (row * D + k) * D;
                        ExtField acc_k = ExtField::zero();
                        for (uint32_t c = 0; c < D; ++c) {
                            const Fp w = weight(rkd + c);
                            if (w.v != 0ULL) acc_k += eq_mm_c[c] * w;
                        }
                        acc += eq_mm_k[k] * acc_k;
                    }
                }
                t3[T3_WB_TILDE][row] = acc;
            }
        });
    }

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
        std::chrono::steady_clock::time_point t3c0{};
        if (prof != nullptr) {
            t3c0 = std::chrono::steady_clock::now();
            prof->tree3_fold_ms += std::chrono::duration<double, std::milli>(t3c0 - t3f0).count();
        }
        std::vector<std::span<const ExtField>> t3_spans(NUM_TREE3_TABLES);
        for (uint32_t i = 0; i < NUM_TREE3_TABLES; ++i) t3_spans[i] = t3[i];
        out.tree3 = JointMasterTree::commit_ext(plan.tree3_layout, seed3, t3_spans, prefer_cuda);
        if (prof != nullptr) {
            prof->tree3_commit_only_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t3c0).count();
            prof->tree3_commit_ms = prof->tree3_fold_ms + prof->tree3_commit_only_ms;
        }
    }
    for (auto& tbl : t3) release_vec(tbl);
    release_vec(t3);
    if (host_memory_tight_for_trim(T)) trim_host_heap();

#if defined(ARCHZKP_CUDA_ENABLED)
    if (carry_mm_bars) {
        (void)cuda::cuda_retain_lin_mm_bars(
            lin_bar_cache, model.src_X, model.wid, D, cache_peak_vram, out.mm_bars);
        lin_bar_cache.release();
    }
#endif
    const uint32_t tid3 = pcs.register_tree(&out.tree3, &tr);
    ARCHZKP_CHECK(tid3 == 3U);
    return out;
}

// ============================================================================
// 8. Exact O(B_attn * T * D) Prefix/Suffix Contraction Prover for ZC[18]
// ============================================================================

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
    std::span<const int32_t> q_hat,
    std::span<const int32_t> k_attn,
    ProverPcsSession& pcs,
    JaggedTreeClaimSink& t1_sink,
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
        ExtField val = ExtField::zero();
        if (tm.tree_idx == t1_sink.tree_idx) {
            val = t1_sink.eval_logical_mle(tm.table_id, tm.point);
        } else {
            val = pcs.tree(tm.tree_idx).eval_table_mle(tm.table_id, tm.point);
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
    // Phase 1: c-rounds (r = 0 .. l_D - 1), GPU-accelerated prefix/suffix scans (with OpenMP CPU fallback)!
    // ------------------------------------------------------------------------
    std::vector<ExtField> Qlo, Qhi, K_cur, Krev;
    bool did_gpu_phase1 = false;
    bool folded_ab_on_device = false;
    uint32_t b_rounds_done = 0;
    std::array<std::vector<ExtField>, 4> b_summary;
    ExtField i_le_end = ExtField::zero();
    ExtField eq_ab_end = ExtField::zero();
#if defined(ARCHZKP_CUDA_ENABLED)
    if (pcs.prefer_cuda() && is_cuda_available() && static_cast<size_t>(H) * T * D >= 65536ULL) {
        cuda::AttnQkTriFoldedAb ab;
        did_gpu_phase1 = cuda::cuda_attn_qk_tri_fold(
            H, T, D, q_hat, k_attn, eq_h, eq_a, eq_b, commit_plain_round,
            Qlo, Qhi, K_cur, Krev, ab);
        b_rounds_done = ab.b_rounds;
        b_summary = std::move(ab.b_summary);
        if (ab.complete) {
            folded_ab_on_device = true;
            i_le_end = ab.i_le;
            eq_ab_end = ab.eq_ab;
        }
    }
#endif
    if (!did_gpu_phase1) {
        // Round r = 0 directly from compact int32_t bus.Q_hat & bus.K_attn (unit-stride cp inner loop, 64x fewer Ext*Ext!)
        const uint32_t half_D0 = D >> 1U;
        std::array<ExtField, 4> f_ev0 = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        {
            const int n_threads =
#if defined(_OPENMP)
                (H >= 4U && static_cast<size_t>(H) * T * half_D0 >= 4096ULL) ? omp_get_max_threads() : 1;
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
                std::vector<ExtField> plo0(half_D0), plo1(half_D0), suf0(half_D0), suf1(half_D0);
                ExtField loc0 = ExtField::zero();
                ExtField loc1 = ExtField::zero();
                ExtField loc2 = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
                    const uint32_t h = static_cast<uint32_t>(h_i);
                    const int32_t* qh_h = q_hat.data() + static_cast<size_t>(h) * T * D;
                    const int32_t* ka_h = k_attn.data() + static_cast<size_t>(h) * T * D;

                    std::fill(plo0.begin(), plo0.end(), ExtField::zero());
                    std::fill(plo1.begin(), plo1.end(), ExtField::zero());
                    ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();

                    // Lower-half prefix sum: P_lo[a] = sum_{b=0..a} eq_b[b] * K[h, b, c]
                    for (uint32_t a = 0; a < Th; ++a) {
                        const ExtField wb = eq_b[a];
                        const ExtField wa = eq_a[a];
                        const int32_t* ka_a = ka_h + static_cast<size_t>(a) * D;
                        const int32_t* qh_a = qh_h + static_cast<size_t>(a) * D;
                        ExtField s0 = ExtField::zero(), s1 = ExtField::zero(), s2 = ExtField::zero();
                        for (uint32_t cp = 0; cp < half_D0; ++cp) {
                            const int32_t k0i = ka_a[2U * cp];
                            const int32_t k1i = ka_a[2U * cp + 1U];
                            if (k0i != 0) plo0[cp] += wb * Fp::from_signed(k0i);
                            if (k1i != 0) plo1[cp] += wb * Fp::from_signed(k1i);
                            const Fp ql0 = Fp::from_signed(qh_a[2U * cp]);
                            const Fp ql1 = Fp::from_signed(qh_a[2U * cp + 1U]);
                            const Fp ql2 = ql1 + (ql1 - ql0);
                            const ExtField p0 = plo0[cp];
                            const ExtField p1 = plo1[cp];
                            const ExtField p2 = p1 + (p1 - p0);
                            s0 += p0 * ql0;
                            s1 += p1 * ql1;
                            s2 += p2 * ql2;
                        }
                        a0 += wa * s0;
                        a1 += wa * s1;
                        a2 += wa * s2;
                    }

                    // Upper-half suffix sum: P_hi[a] = sum_{b=a+1..T-1} eq_b[b] * K_rev[h, b, c]
                    std::fill(suf0.begin(), suf0.end(), ExtField::zero());
                    std::fill(suf1.begin(), suf1.end(), ExtField::zero());
                    for (uint32_t b = Th; b < T; ++b) {
                        const ExtField wb = eq_b[b];
                        const uint32_t b_rev = T - 1U - b;
                        const int32_t* ka_br = ka_h + static_cast<size_t>(b_rev) * D;
                        for (uint32_t cp = 0; cp < half_D0; ++cp) {
                            const int32_t k0i = ka_br[2U * cp];
                            const int32_t k1i = ka_br[2U * cp + 1U];
                            if (k0i != 0) suf0[cp] += wb * Fp::from_signed(k0i);
                            if (k1i != 0) suf1[cp] += wb * Fp::from_signed(k1i);
                        }
                    }
                    for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                        const uint32_t a = static_cast<uint32_t>(a_s);
                        const uint32_t a_rev = T - 1U - a;
                        const ExtField wa = eq_a[a];
                        const int32_t* qh_ar = qh_h + static_cast<size_t>(a_rev) * D;
                        ExtField s0 = ExtField::zero(), s1 = ExtField::zero(), s2 = ExtField::zero();
                        for (uint32_t cp = 0; cp < half_D0; ++cp) {
                            const Fp qh0 = Fp::from_signed(qh_ar[2U * cp]);
                            const Fp qh1 = Fp::from_signed(qh_ar[2U * cp + 1U]);
                            const Fp qh2 = qh1 + (qh1 - qh0);
                            const ExtField p0 = suf0[cp];
                            const ExtField p1 = suf1[cp];
                            const ExtField p2 = p1 + (p1 - p0);
                            s0 += p0 * qh0;
                            s1 += p1 * qh1;
                            s2 += p2 * qh2;
                        }
                        a0 += wa * s0;
                        a1 += wa * s1;
                        a2 += wa * s2;
                        if (a > 0U) {
                            const ExtField wb = eq_b[a];
                            const int32_t* ka_ar = ka_h + static_cast<size_t>(a_rev) * D;
                            for (uint32_t cp = 0; cp < half_D0; ++cp) {
                                const int32_t k0i = ka_ar[2U * cp];
                                const int32_t k1i = ka_ar[2U * cp + 1U];
                                if (k0i != 0) suf0[cp] += wb * Fp::from_signed(k0i);
                                if (k1i != 0) suf1[cp] += wb * Fp::from_signed(k1i);
                            }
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

        // Parallel-allocate & fold round 0 directly into fixed-stride half_D0 ExtField arrays
        const size_t str_D = half_D0;
#if defined(_OPENMP)
#pragma omp parallel sections if (static_cast<size_t>(H) * T * str_D >= 65536ULL)
#endif
        {
#if defined(_OPENMP)
#pragma omp section
#endif
            Qlo.resize(static_cast<size_t>(H) * Th * str_D);
#if defined(_OPENMP)
#pragma omp section
#endif
            Qhi.resize(static_cast<size_t>(H) * Th * str_D);
#if defined(_OPENMP)
#pragma omp section
#endif
            K_cur.resize(static_cast<size_t>(H) * T * str_D);
#if defined(_OPENMP)
#pragma omp section
#endif
            Krev.resize(static_cast<size_t>(H) * T * str_D);
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(H) * T * str_D >= 8192ULL)
#endif
        for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
            const uint32_t h = static_cast<uint32_t>(h_i);
            const int32_t* qh_h = q_hat.data() + static_cast<size_t>(h) * T * D;
            const int32_t* ka_h = k_attn.data() + static_cast<size_t>(h) * T * D;
            for (uint32_t a = 0; a < Th; ++a) {
                const size_t dst = (static_cast<size_t>(h) * Th + a) * str_D;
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
                const size_t dst = (static_cast<size_t>(h) * T + b) * str_D;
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

        // Rounds r = 1 .. l_D - 1 on folded ExtField arrays (unit-stride inner loop + zero-alloc in-place fold!)
        uint32_t cur_D = half_D0;
        for (uint32_t r = 1U; r < l_D; ++r) {
            const uint32_t next_D = cur_D >> 1U;
            std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            const int n_threads =
#if defined(_OPENMP)
                (H >= 4U && static_cast<size_t>(H) * T * next_D >= 2048ULL) ? omp_get_max_threads() : 1;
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
                std::vector<ExtField> plo0(next_D), plo1(next_D), suf0(next_D), suf1(next_D);
                ExtField loc0 = ExtField::zero(), loc1 = ExtField::zero(), loc2 = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t h_i = 0; h_i < static_cast<int64_t>(H); ++h_i) {
                    const uint32_t h = static_cast<uint32_t>(h_i);
                    const ExtField* ql_h = Qlo.data() + static_cast<size_t>(h) * Th * str_D;
                    const ExtField* qh_h = Qhi.data() + static_cast<size_t>(h) * Th * str_D;
                    const ExtField* k_h = K_cur.data() + static_cast<size_t>(h) * T * str_D;
                    const ExtField* kr_h = Krev.data() + static_cast<size_t>(h) * T * str_D;

                    std::fill(plo0.begin(), plo0.end(), ExtField::zero());
                    std::fill(plo1.begin(), plo1.end(), ExtField::zero());
                    ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();
                    for (uint32_t a = 0; a < Th; ++a) {
                        const ExtField wb = eq_b[a];
                        const ExtField wa = eq_a[a];
                        const ExtField* k_a = k_h + static_cast<size_t>(a) * str_D;
                        const ExtField* ql_a = ql_h + static_cast<size_t>(a) * str_D;
                        ExtField s0 = ExtField::zero(), s1 = ExtField::zero(), s2 = ExtField::zero();
                        for (uint32_t cp = 0; cp < next_D; ++cp) {
                            plo0[cp] += wb * k_a[2U * cp];
                            plo1[cp] += wb * k_a[2U * cp + 1U];
                            const ExtField ql0 = ql_a[2U * cp];
                            const ExtField ql1 = ql_a[2U * cp + 1U];
                            const ExtField ql2 = ql1 + (ql1 - ql0);
                            const ExtField p0 = plo0[cp];
                            const ExtField p1 = plo1[cp];
                            const ExtField p2 = p1 + (p1 - p0);
                            s0 += p0 * ql0;
                            s1 += p1 * ql1;
                            s2 += p2 * ql2;
                        }
                        a0 += wa * s0;
                        a1 += wa * s1;
                        a2 += wa * s2;
                    }
                    std::fill(suf0.begin(), suf0.end(), ExtField::zero());
                    std::fill(suf1.begin(), suf1.end(), ExtField::zero());
                    for (uint32_t b = Th; b < T; ++b) {
                        const ExtField wb = eq_b[b];
                        const ExtField* kr_b = kr_h + static_cast<size_t>(b) * str_D;
                        for (uint32_t cp = 0; cp < next_D; ++cp) {
                            suf0[cp] += wb * kr_b[2U * cp];
                            suf1[cp] += wb * kr_b[2U * cp + 1U];
                        }
                    }
                    for (int32_t a_s = static_cast<int32_t>(Th) - 1; a_s >= 0; --a_s) {
                        const uint32_t a = static_cast<uint32_t>(a_s);
                        const ExtField wa = eq_a[a];
                        const ExtField* qh_a = qh_h + static_cast<size_t>(a) * str_D;
                        ExtField s0 = ExtField::zero(), s1 = ExtField::zero(), s2 = ExtField::zero();
                        for (uint32_t cp = 0; cp < next_D; ++cp) {
                            const ExtField qh0 = qh_a[2U * cp];
                            const ExtField qh1 = qh_a[2U * cp + 1U];
                            const ExtField qh2 = qh1 + (qh1 - qh0);
                            const ExtField p0 = suf0[cp];
                            const ExtField p1 = suf1[cp];
                            const ExtField p2 = p1 + (p1 - p0);
                            s0 += p0 * qh0;
                            s1 += p1 * qh1;
                            s2 += p2 * qh2;
                        }
                        a0 += wa * s0;
                        a1 += wa * s1;
                        a2 += wa * s2;
                        if (a > 0U) {
                            const ExtField wb = eq_b[a];
                            const ExtField* kr_a = kr_h + static_cast<size_t>(a) * str_D;
                            for (uint32_t cp = 0; cp < next_D; ++cp) {
                                suf0[cp] += wb * kr_a[2U * cp];
                                suf1[cp] += wb * kr_a[2U * cp + 1U];
                            }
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

            // In-place per-row fold (zero allocations, zero page faults, cp <= 2*cp!)
            auto fold_last_axis_inplace = [&](std::vector<ExtField>& v, size_t rows) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rows * next_D >= 8192ULL)
#endif
                for (int64_t row_i = 0; row_i < static_cast<int64_t>(rows); ++row_i) {
                    ExtField* row_p = v.data() + static_cast<size_t>(row_i) * str_D;
                    for (uint32_t cp = 0; cp < next_D; ++cp) {
                        const ExtField v0 = row_p[2U * cp];
                        row_p[cp] = v0 + gr * (row_p[2U * cp + 1U] - v0);
                    }
                }
            };
            fold_last_axis_inplace(Qlo, static_cast<size_t>(H) * Th);
            fold_last_axis_inplace(Qhi, static_cast<size_t>(H) * Th);
            fold_last_axis_inplace(K_cur, static_cast<size_t>(H) * T);
            fold_last_axis_inplace(Krev, static_cast<size_t>(H) * T);
            cur_D = next_D;
        }
        ARCHZKP_CHECK(cur_D == 1U);
        if (str_D > 1ULL) {
            auto compact_stride = [&](std::vector<ExtField>& v, size_t rows) {
                for (size_t i = 0; i < rows; ++i) {
                    v[i] = v[i * str_D];
                }
                v.resize(rows);
            };
            compact_stride(Qlo, static_cast<size_t>(H) * Th);
            compact_stride(Qhi, static_cast<size_t>(H) * Th);
            compact_stride(K_cur, static_cast<size_t>(H) * T);
            compact_stride(Krev, static_cast<size_t>(H) * T);
        }
    }

    if (!folded_ab_on_device) {
        // ------------------------------------------------------------------------
        // Phase 2: b-rounds (r = l_D .. l_D + l_T - 1), O(H * T) via block-triangular recurrence
        // ------------------------------------------------------------------------
        std::vector<ExtField> eq_b_cur = std::move(eq_b);
        std::vector<ExtField> r_b_vec(l_T);
        auto fold_bound_axis = [](std::vector<ExtField>& v, const ExtField& g) {
            const size_t n = v.size() / 2ULL;
            for (size_t i = 0; i < n; ++i) {
                const ExtField v0 = v[2ULL * i];
                v[i] = v0 + g * (v[2ULL * i + 1ULL] - v0);
            }
            v.resize(n);
        };
        for (uint32_t j = 0; j < b_rounds_done; ++j) {
            r_b_vec[j] = gammas[l_D + j];
            fold_bound_axis(eq_b_cur, r_b_vec[j]);
        }
        if (b_rounds_done < l_T) {
            auto summaries = std::move(b_summary);
            auto& S_lo = summaries[0];
            auto& D_lo = summaries[1];
            auto& S_hi = summaries[2];
            auto& D_hi = summaries[3];
            if (b_rounds_done == 0U) {
                for (auto& v : summaries) v.resize(static_cast<size_t>(H) * Th);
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
            }

            uint32_t cur_B = T >> b_rounds_done;
            uint32_t n_blk = Th >> b_rounds_done;

            // Sub-phase 2A: j = 0 .. l_Th - 1 (binding low l_Th bits of b while b_msb is still free)
            for (uint32_t j = b_rounds_done; j < l_Th; ++j) {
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

        i_le_end = i_le_a[0];
        eq_ab_end = eq_a[0] * eq_b_end;
    }
    const ExtField om_ile_end = ext_one - i_le_end;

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
    if (!t1_sink.try_intercept_claim(claim0)) {
        pcs.add_claim(std::move(claim0));
    }

    // 5. Record leaf claim for PCS-backed private column priv_cols[3] (K_attn)
    for (size_t c = 0; c < n_priv; ++c) {
        if (!priv_cols[c].is_virtual) {
            LinearForm leaf_cl;
            const auto sub_pt = priv_cols[c].endpoint_sub_point(gammas);
            leaf_cl.add_table_eval(priv_cols[c].tree_idx, priv_cols[c].table_id, sub_pt, ExtField::one());
            leaf_cl.add_mask(end_slot_base + static_cast<uint32_t>(c), beta);
            leaf_cl.add_const(-prf.end_values[c]);
            if (!t1_sink.try_intercept_claim(leaf_cl)) {
                pcs.add_claim(std::move(leaf_cl));
            }
        }
    }

    return {std::move(prf), std::move(out)};
}

// ============================================================================
// 9. Shared Prover/Verifier Constraints Engine (100% Lockstep Transcript & Claims!)
// ============================================================================

template <bool IsProver, bool FinalizePcs = true, typename PcsSession, typename ProofT>
void run_online_constraints(const TierConfig& tier,
                            const TokenizerSpec& tok,
                            const SessionDims& sdims,
                            const OnlinePoolPlan& plan,
                            const OnlineRoundChallenges& ch,
                            const std::vector<uint32_t>& prompt,
                            const std::vector<uint32_t>& response,
                            PcsSession& pcs,
                            JaggedTreeClaimSink& t1_sink,
                            const Tree1JaggedAliases& t1_aliases,
                            const std::array<FnEvalTarget, NUM_FN_SLICES>& fn_targets,
                            Transcript& tr,
                            ProofT& proof_inout,
                            const JointMasterTree* tree2_opt,
                            std::span<const int32_t> q_hat_sp,
                            std::span<const int32_t> k_attn_sp,
                            RetainedI32Buf* q_hat_owned_opt,
                            RetainedI32Buf* k_attn_owned_opt
#if defined(ARCHZKP_CUDA_ENABLED)
                            ,
                            cuda::ScopedGpuTreeDataCache* gpu_tree_cache_opt = nullptr,
                            cuda::GpuLinBarCache* mm_bars_opt = nullptr,
                            JointMasterTree* packed_tree1_opt = nullptr
#endif
                            ,
                            PoolsProfile* prof = nullptr
                            ) {
    if constexpr (!IsProver) {
        (void)q_hat_sp;
        (void)k_attn_sp;
        (void)q_hat_owned_opt;
        (void)k_attn_owned_opt;
        (void)prof;
    }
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
    const Fp fp_2048 = Fp::from_raw_unchecked(2048ULL);
    const Fp fp_4096 = Fp::from_raw_unchecked(4096ULL);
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

    auto add_claim_t1 = [&](LinearForm lf) {
        if (!t1_sink.try_intercept_claim(lf)) {
            pcs.add_claim(std::move(lf));
        }
    };

    // Helpers to bind virtual packed range slices at ZeroCheck endpoints (routed via Tree 1 Jagged sink!)
    auto bind_u16 = [&](const HiddenScalarRef& href, U16SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u16_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u16_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };
    auto bind_u12 = [&](const HiddenScalarRef& href, U12SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u12_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u12_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };
    auto bind_u8 = [&](const HiddenScalarRef& href, U8SliceId sid, std::span<const ExtField> sub_pt) {
        const auto& pl = plan.u8_plan.slice(sid);
        LinearForm lf;
        lf.add_hidden(href, ext_one);
        lf.add_table_eval(1U, plan.t1_u8_base + pl.chunk_idx, pl.extend_point(sub_pt), -ext_one);
        add_claim_t1(std::move(lf));
    };

    // Zero-copy base-field virtual spans directly into Tree 1's contiguous jagged data_fp_ buffer!
    auto get_u16_fp = [&](U16SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u16_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u16_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u12_fp = [&](U12SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u12_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u12_base + pl.chunk_idx, pl.offset, pl.num_elems);
        } else {
            return {};
        }
    };
    auto get_u8_fp = [&](U8SliceId sid) -> VirtualExtColData {
        if constexpr (IsProver) {
            const auto& pl = plan.u8_plan.slice(sid);
            return tree1_slice_data(t1_sink, plan.t1_u8_base + pl.chunk_idx, pl.offset, pl.num_elems);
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
            std::chrono::steady_clock::time_point z0{};
            if (prof != nullptr) z0 = std::chrono::steady_clock::now();
            auto [zp, zout] = prove_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, pcs, tr, start_form, tau_given, virt_data, &t1_sink);
            if (prof != nullptr) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - z0).count();
                prof->zerocheck_ms += ms;
                prof->zc_each_ms[zc_idx] += ms;
            }
            proof_inout.zc_proofs[zc_idx] = std::move(zp);
            return std::move(zout);
        } else {
            (void)virt_data;
            return verify_gruen_zerocheck(
                stmt_id, mode, shp, priv_cols, pub_cols, poly, proof_inout.zc_proofs[zc_idx],
                pcs, tr, start_form, tau_given, &t1_sink);
        }
    };

    auto run_logup = [&](size_t lu_idx,
                         std::string_view stmt_id,
                         std::span<const LogUpQuerySpec> queries,
                         const LogUpTableSpec& table) {
        if constexpr (IsProver) {
            std::chrono::steady_clock::time_point l0{};
            if (prof != nullptr) l0 = std::chrono::steady_clock::now();
            proof_inout.logup_proofs[lu_idx] = prove_logup_gkr(stmt_id, queries, table, pcs, tr, &t1_sink);
            if (prof != nullptr) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - l0).count();
                prof->logup_gkr_ms += ms;
                prof->lu_each_ms[lu_idx] += ms;
            }
        } else {
            verify_logup_gkr(stmt_id, queries, table, proof_inout.logup_proofs[lu_idx], pcs, tr, &t1_sink);
        }
    };

    auto run_auth_fold = [&](std::string_view stmt_id,
                             const PcsColRef& src_ref,
                             const PcsColRef& folded_ref,
                             std::span<const uint32_t> full_shape,
                             std::span<const uint32_t> fold_axes,
                             std::span<const ExtField> alpha_fold) {
        if constexpr (IsProver) {
            std::chrono::steady_clock::time_point a0{};
            if (prof != nullptr) a0 = std::chrono::steady_clock::now();
            prove_auth_fold(stmt_id, src_ref, folded_ref, full_shape, fold_axes, alpha_fold, pcs, tr, &t1_sink);
            if (prof != nullptr) {
                prof->af_claims_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - a0).count();
            }
        } else {
            verify_auth_fold(stmt_id, src_ref, folded_ref, full_shape, fold_axes, alpha_fold, pcs, tr, &t1_sink);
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
        add_claim_t1(std::move(lf));
    };

    // Deferred 2D base-field I_le(a, b) virtual vector (allocated only for ZC[20..22], then freed!)
    std::vector<Fp> i_le_fp;

    // ------------------------------------------------------------------------
    // A. Step 1: X[0] == 0, EmbedPool, Output-Only K_pad Greedy & Logit Link
    // ------------------------------------------------------------------------
    {
        const std::vector<ExtField> zero_s(log2_exact_u64(tier.S_cap), ExtField::zero());
        const std::array<std::vector<ExtField>, 3> ax = {zero_s, ch.alpha_x0_t, ch.alpha_x0_c};
        LinearForm lf_x0;
        lf_x0.add_table_eval(1U, T1_X, join_axis_points(ax), ext_one);
        add_claim_t1(std::move(lf_x0));
    }

    // AuthFolds for Step 1 (X_logit_t uses exact popcount(V_tok) binary sub-cube decomposition over [0, V_tok)!)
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

        // Exact [0, V_tok) binary sub-cube decomposition for X_logit_t_fold (0 wire bytes, 0 mask slots!):
        // T2_X_LOGIT_T_FOLD(tau_t) == sum_{v=0}^{V_tok-1} eq(alpha_v, v) * X(S_cap - B_V + v/D, tau_t, v%D).
        {
            const uint32_t l_D = log2_exact_u64(D);
            const uint32_t l_BV = log2_exact_u64(tok.B_V);
            const uint32_t l_V = l_BV + l_D;
            const uint32_t hi_bits = log2_exact_u64(tier.S_cap) - l_BV;
            const auto alpha_v = join_axis_points(a_bvc);  // len l_V: low l_D = alpha_lc, high l_BV = alpha_bv
            tr.absorb_u64("s1/fold_x_logit_t/v_tok", tok.V_tok);
            const auto tau_t = tr.squeeze_ext_vec("s1/fold_x_logit_t/tau", log2_exact_u64(T));

            LinearForm lf;
            lf.add_table_eval(2U, T2_X_LOGIT_T_FOLD, tau_t, ext_one);
            const uint64_t v_tok = tok.V_tok;
            for (uint32_t p = 0U; p <= l_V; ++p) {
                if (((v_tok >> p) & 1ULL) == 0ULL) continue;
                const uint64_t pref = (p == l_V) ? 0ULL : (v_tok & ~((1ULL << (p + 1U)) - 1ULL));
                ExtField wp = ExtField::one();
                std::vector<ExtField> v_pt(l_V);
                for (uint32_t k = 0U; k < p; ++k) {
                    v_pt[k] = alpha_v[k];
                }
                for (uint32_t k = p; k < l_V; ++k) {
                    const bool bit_one = (((pref >> k) & 1ULL) != 0ULL);
                    wp *= bit_one ? alpha_v[k] : (ext_one - alpha_v[k]);
                    v_pt[k] = bit_one ? ext_one : ExtField::zero();
                }
                std::vector<ExtField> c_pt(v_pt.begin(), v_pt.begin() + static_cast<ptrdiff_t>(l_D));
                std::vector<ExtField> s_pt(v_pt.begin() + static_cast<ptrdiff_t>(l_D), v_pt.end());
                for (uint32_t hb = 0U; hb < hi_bits; ++hb) s_pt.push_back(ext_one);
                const std::array<std::vector<ExtField>, 3> full_ax = {std::move(s_pt), tau_t, std::move(c_pt)};
                lf.add_table_eval(1U, T1_X, join_axis_points(full_ax), -wp);
            }
            add_claim_t1(std::move(lf));
        }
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

    // ZC[3]: s1/greedy_pw over Output-Only (K_pad, V_pad) with 2D-strided Jagged K_pad*V_tok tables!
    {
        const ExtField eta = tr.squeeze_ext("s1/greedy_eta");
        const std::vector<uint32_t> shp = {K_pad, V_pad};
        const std::array<PcsColRef, 7> priv = {
            mk_ref("Z_logit_k", 1, T1_Z_LOGIT_K, shp),
            mk_ref("z_star_k", 1, T1_Z_STAR_K, shp, {0U}),
            mk_ref("dg_l0", 1, t1_aliases.dg_l0_2d, shp),
            mk_ref("dg_l1", 1, t1_aliases.dg_l1_2d, shp),
            mk_virt_ref("v_iwin", shp),
            mk_virt_ref("v_mchk", shp),
            mk_virt_ref("v_mchk_tie", shp),
        };
        AlignedFpBuffer iwin_fp, mchk_fp, mchktie_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t kv = static_cast<size_t>(K_pad) * V_pad;
            iwin_fp = AlignedFpBuffer(kv, /*zero_init_parallel=*/false);
            mchk_fp = AlignedFpBuffer(kv, /*zero_init_parallel=*/false);
            mchktie_fp = AlignedFpBuffer(kv, /*zero_init_parallel=*/false);
            Fp* iw_p = iwin_fp.data();
            Fp* mc_p = mchk_fp.data();
            Fp* mt_p = mchktie_fp.data();
            const uint8_t* vv_p = tok.valid_vocab.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (K_pad >= 4U)
#endif
            for (int64_t k_i = 0; k_i < static_cast<int64_t>(K_pad); ++k_i) {
                const uint32_t k = static_cast<uint32_t>(k_i);
                const size_t base = static_cast<size_t>(k) * V_pad;
                if (k >= R_len) {
                    std::memset(static_cast<void*>(iw_p + base), 0, static_cast<size_t>(V_pad) * sizeof(Fp));
                    std::memset(static_cast<void*>(mc_p + base), 0, static_cast<size_t>(V_pad) * sizeof(Fp));
                    std::memset(static_cast<void*>(mt_p + base), 0, static_cast<size_t>(V_pad) * sizeof(Fp));
                } else {
                    const uint32_t wk = response[k];
                    for (uint32_t v = 0U; v < V_pad; ++v) {
                        iw_p[base + v] = (v == wk) ? Fp::one() : Fp::zero();
                        const bool valid = (vv_p[v] == 1U);
                        mc_p[base + v] = valid ? Fp::one() : Fp::zero();
                        mt_p[base + v] = (valid && v < wk) ? Fp::one() : Fp::zero();
                    }
                }
            }
            vd = {VirtualExtColData{{}, iwin_fp.span()}, VirtualExtColData{{}, mchk_fp.span()},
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
        iwin_fp.reset();
        mchk_fp.reset();
        mchktie_fp.reset();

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
            add_claim_t1(std::move(lf));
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
#if defined(ARCHZKP_CUDA_ENABLED)
        cuda::ScopedGpuTreeDataCache mm_iop_cache;
        if constexpr (IsProver) {
            if (mm_bars_opt != nullptr && mm_bars_opt->has_mm_bars()) {
                const size_t elems = static_cast<size_t>(tier.I_mm) * D;
                (void)cuda::cuda_register_lin_mm_bars(
                    *mm_bars_opt, {t2_table_ptr_ext(*tree2_opt, T2_U_BAR), elems},
                    {t2_table_ptr_ext(*tree2_opt, T2_W_BAR), elems}, mm_iop_cache);
            }
        }
#endif
        run_zc(4, "s2/mm_dot", ZeroCheckMode::SUM, shp, priv, pub, poly, &start_f);
#if defined(ARCHZKP_CUDA_ENABLED)
        if constexpr (IsProver) {
            mm_iop_cache.release();
            if (mm_bars_opt != nullptr) mm_bars_opt->release();
        }
#endif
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
        poly.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
            const auto rels = eval_srs12_local(p[0], p[2], p[3], p[4], p[1], p[5], p[6], p[7]);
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
        poly.eval_ext = [eta, ext_16, ext_23](const ExtField* p, const ExtField*) -> ExtField {
            const ExtField r0 = p[1] - p[2] * p[0];
            const auto r_nm = eval_srs12_local(p[1] * p[3], p[7], p[8], p[9], p[5], p[10], p[11], p[12]);
            const ExtField n_mid = p[7] + ext_16 * p[8] - ext_23;
            const auto r_yn = eval_srs12_local(n_mid * p[4], p[13], p[14], p[15], p[6], p[16], p[17], ExtField::zero());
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

    // (ZC[12] s3/rope_half_pw & ZC[13] s3/swiglu_pw already executed pre-Tree-2 in run_pre_tree2_fn_zcs!)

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
        poly.eval_ext = [eta, ext_one, ext_two, ext_16, fp_24p1, fp_32](
                            const ExtField* p, const ExtField*) -> ExtField {
            const auto r_qh = eval_srs12_local(p[0] * p[1], p[5], p[6], p[7], p[2], p[8], p[9], ExtField::zero());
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

    // (ZC[15] s4/attn_tri_pw & ZC[16] s4/attn_diag_pw already executed pre-Tree-2 in run_pre_tree2_fn_zcs!)

    // Materialize 2D base-field I_le(a, b) virtual vector for ZC[20..22] (and release right after ZC[22])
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
            std::vector<Fp> decoded_diag;
            const auto sqkd_fp = tree1_host_slice(t1_sink, T1_ATTN_SQK_DIAG, 0, ht_tot / 2, decoded_diag);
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
            add_claim_t1(std::move(l_bthi));

            std::vector<ExtField> rt_lo(ax[1].begin(), ax[1].end() - 1);
            const std::array<std::vector<ExtField>, 2> p_d = {ax[0], rt_lo};
            LinearForm l_sd;
            l_sd.add_hidden(zout.end_refs[6], ext_one);
            l_sd.add_table_eval(1U, T1_ATTN_SQK_DIAG, join_axis_points(p_d), -ext_one);
            add_claim_t1(std::move(l_sd));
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
            std::chrono::steady_clock::time_point z0{};
            if (prof != nullptr) z0 = std::chrono::steady_clock::now();
            auto [zp, zo] = prove_attn_qk_tri_contracted(
                tier, T, tau_qk, priv, pub, poly, start_f, q_hat_sp, k_attn_sp, pcs, t1_sink, tr);
            if (prof != nullptr) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - z0).count();
                prof->zerocheck_ms += ms;
                prof->zc_each_ms[18] += ms;
            }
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
            add_claim_t1(std::move(l_ile));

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
                add_claim_t1(std::move(lf));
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
            add_claim_t1(std::move(l_kr));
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

        std::vector<Fp> qhd_fp, kd_fp;
        std::vector<VirtualExtColData> vd;
        if constexpr (IsProver) {
            const size_t hth = static_cast<size_t>(tier.B_attn) * Th;
            const size_t sz = hth * D;
            qhd_fp.resize(sz);
            kd_fp.resize(sz);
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
                    qhd_fp[dst + c] = Fp::from_signed(q_hat_sp[src + c]);
                    kd_fp[dst + c] = Fp::from_signed(k_attn_sp[src + c]);
                }
            }
            if (q_hat_owned_opt != nullptr) q_hat_owned_opt->release();
            if (k_attn_owned_opt != nullptr) k_attn_owned_opt->release();
            if ((q_hat_owned_opt != nullptr || k_attn_owned_opt != nullptr) && host_memory_tight_for_trim(T)) {
                trim_host_heap();
            }
            vd = {VirtualExtColData{{}, qhd_fp}, VirtualExtColData{{}, kd_fp}};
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
        release_vec(qhd_fp);
        release_vec(kd_fp);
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
            add_claim_t1(std::move(lq));

            LinearForm lk;
            lk.add_hidden(zout.end_refs[1], ext_one);
            lk.add_table_eval(1U, T1_K_ATTN, pt3, -ext_one);
            add_claim_t1(std::move(lk));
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
        add_claim_t1(std::move(l_ile));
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
            std::vector<Fp> decoded_diag;
            const auto ed_fp = tree1_host_slice(t1_sink, T1_ATTN_E_DIAG, 0, hth, decoded_diag);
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

    // LU[9]: s5/lu_u16_unified (II.4: u16 (incl. dg_l0) + MSB-paired u12 (x, 16*x) + MSB-paired u8 (x, 256*x incl. dg_l1) -> T_u16)
    {
        std::vector<LogUpQuerySpec> qs;
        qs.reserve(plan.u16_plan.num_chunks() +
                   plan.u12_plan.num_chunks() + plan.u8_plan.num_chunks());

        auto push_range_q = [&](std::string lbl, uint32_t tid, const std::vector<uint32_t>& shp) {
            LogUpQuerySpec q;
            q.label = std::move(lbl);
            q.full_shape = shp;
            q.cols = {LookupAffineCol::from_priv(mk_ref(q.label + "_col", 1, tid, shp), Fp::one(), Fp::zero())};
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(shp);
            qs.push_back(std::move(q));
        };

        auto push_range_pair_q = [&](std::string lbl, uint32_t tid, const std::vector<uint32_t>& sub_shp, Fp scale1) {
            std::vector<uint32_t> pair_shp;
            pair_shp.reserve(sub_shp.size() + 1U);
            pair_shp.push_back(2U);
            pair_shp.insert(pair_shp.end(), sub_shp.begin(), sub_shp.end());
            std::vector<uint32_t> kept;
            kept.reserve(sub_shp.size());
            for (size_t i = 0; i < sub_shp.size(); ++i) kept.push_back(static_cast<uint32_t>(i + 1U));

            LogUpQuerySpec q;
            q.label = std::move(lbl);
            q.full_shape = pair_shp;
            q.cols = {LookupAffineCol::from_priv_msb_pair(
                mk_ref(q.label + "_col", 1, tid, pair_shp, std::move(kept)),
                Fp::one(), Fp::zero(), scale1, Fp::zero())};
            q.mu_is_public = true;
            q.mu_pub = PublicCol::const_one(pair_shp);
            qs.push_back(std::move(q));
        };

        for (size_t c = 0; c < plan.u16_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u16_plan.chunk_lens[c]);
            push_range_q("u16_c" + std::to_string(c), plan.t1_u16_base + static_cast<uint32_t>(c), shp);
        }
        for (size_t c = 0; c < plan.u12_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u12_plan.chunk_lens[c]);
            const uint32_t tid = plan.t1_u12_base + static_cast<uint32_t>(c);
            push_range_pair_q("u12_c" + std::to_string(c), tid, shp, Fp::from_raw_unchecked(16ULL));
        }
        for (size_t c = 0; c < plan.u8_plan.num_chunks(); ++c) {
            const auto shp = flat_chunk_shape(plan.u8_plan.chunk_lens[c]);
            const uint32_t tid = plan.t1_u8_base + static_cast<uint32_t>(c);
            push_range_pair_q("u8_c" + std::to_string(c), tid, shp, Fp::from_raw_unchecked(256ULL));
        }

        LogUpTableSpec tbl;
        tbl.label = "T_u16";
        tbl.full_shape = {T_U16_SIZE};
        tbl.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
        tbl.mult_is_public = false;
        tbl.mult_priv = mk_ref("m_u16", 1, T1_M_U16, {T_U16_SIZE});
        run_logup(9, "s5/lu_u16_unified", qs, tbl);
    }

    // II.4 LogUp* Pushforward Evaluation Proof for T_fn (2^19): proves all 5 LUT output claims without committing fn_idx/fn_val!
    {
        const std::vector<uint32_t> shp_swi = {tier.B_swiglu, T, D};
        const std::vector<uint32_t> shp_rope_pair = {2U, tier.B_rope, T, Dh};
        const std::vector<uint32_t> shp_tri = {tier.B_attn, Th, T};
        const std::vector<uint32_t> shp_diag = {tier.B_attn, Th};

        const std::array<LogUpStarQuerySpec, 4> fn_qs = {{
            {
                "fn_swi_silu",
                shp_swi,
                LookupAffineCol::from_priv2(
                    mk_ref("swi_xlo", 1, t1_aliases.swi_xlo, shp_swi), Fp::one(),
                    mk_ref("swi_xhi", 1, T1_SWI_X_HI, shp_swi), fp_16, Fp::zero()),
                fn_targets[FN_SWI_SILU].eval_point,
                fn_targets[FN_SWI_SILU].val_ref,
                false,
                {},
            },
            {
                "fn_rope_cos_sin",
                shp_rope_pair,
                LookupAffineCol::from_priv_msb_pair(
                    mk_ref("rope_phi_cs", 1, t1_aliases.rope_phi, shp_rope_pair, {1U, 2U, 3U}),
                    Fp::one(), fp_cos_off, Fp::one(), fp_sin_off),
                fn_targets[FN_ROPE_COS].eval_point,
                fn_targets[FN_ROPE_COS].val_ref,
                true,
                fn_targets[FN_ROPE_SIN].val_ref,
            },
            {
                "fn_attn_exp_tri",
                shp_tri,
                LookupAffineCol::from_priv(
                    mk_ref("attn_uidx", 1, t1_aliases.attn_uidx, shp_tri), Fp::one(), fp_exp_off),
                fn_targets[FN_ATTN_EXP_TRI].eval_point,
                fn_targets[FN_ATTN_EXP_TRI].val_ref,
                false,
                {},
            },
            {
                "fn_attn_exp_diag",
                shp_diag,
                LookupAffineCol::from_priv(
                    mk_ref("attn_uidx_d", 1, t1_aliases.attn_uidx_d, shp_diag), Fp::one(), fp_exp_off),
                fn_targets[FN_ATTN_EXP_DIAG].eval_point,
                fn_targets[FN_ATTN_EXP_DIAG].val_ref,
                false,
                {},
            },
        }};

        const auto fn_betas = ch.fn_betas();
        const PcsColRef m_push_ref = mk_ref("m_fn_push", 2, T2_M_FN_PUSH, {T_FN_TOTAL_SIZE}, {}, true);
        const PublicCol t_fn_pub = PublicCol::lut_fn_val();
        if constexpr (IsProver) {
            std::chrono::steady_clock::time_point ls0{};
            if (prof != nullptr) ls0 = std::chrono::steady_clock::now();
            proof_inout.lu_fn_proof = prove_logup_star(
                "s5/lu_fn_star", fn_qs, fn_betas, m_push_ref, t_fn_pub, pcs, tr, &t1_sink);
            if (prof != nullptr) {
                prof->logup_star_prove_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ls0).count();
            }
        } else {
            verify_logup_star(
                "s5/lu_fn_star", fn_qs, fn_betas, m_push_ref, t_fn_pub,
                proof_inout.lu_fn_proof, pcs, tr, &t1_sink);
        }
    }

    // II.3 Public-Shape Jagged PCS Reduction for Tree 1 (collapses ALL Tree 1 claims into 1 dense claim!)
    if constexpr (IsProver) {
        std::chrono::steady_clock::time_point jg0{};
        if (prof != nullptr) jg0 = std::chrono::steady_clock::now();
        proof_inout.tree1_jagged_proof = prove_jagged_reduction("onl/tree1_jagged", t1_sink, pcs, tr);
        if (prof != nullptr) {
            prof->jagged_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - jg0).count();
        }
#if defined(ARCHZKP_CUDA_ENABLED)
        // Release IOP scratch and optional host-backed copies before PCS.
        // Tree 1's device-only source stays live through the Step 4 openings.
        if (gpu_tree_cache_opt != nullptr) {
            gpu_tree_cache_opt->release();
        }
        if (pcs.prefer_cuda() && is_cuda_available()) {
            cuda::cuda_iop_release_scratch();
            cuda::cuda_pools_release_scratch();
        }
        if (packed_tree1_opt != nullptr) packed_tree1_opt->release_compact_device_cache();
#endif
    } else {
#if defined(ARCHZKP_CUDA_ENABLED)
        (void)gpu_tree_cache_opt;
#endif
        verify_jagged_reduction("onl/tree1_jagged", t1_sink, proof_inout.tree1_jagged_proof, pcs, tr);
    }

    if constexpr (FinalizePcs) {
        // Finalize unified 4-tree BAT-sigma + Code-Switch PCS!
        if constexpr (IsProver) {
            std::chrono::steady_clock::time_point po0{};
            if (prof != nullptr) po0 = std::chrono::steady_clock::now();
            proof_inout.pcs_proof = pcs.finalize_and_prove(tr);
            if (prof != nullptr) {
                prof->pcs_open_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - po0).count();
            }
        } else {
            pcs.finalize_and_verify(proof_inout.pcs_proof, tr);
        }
    }
}

std::vector<ExtField> corner_point_local(uint64_t idx, uint32_t log2_len) {
    ARCHZKP_CHECK(log2_len < 64U && idx < (1ULL << log2_len));
    std::vector<ExtField> pt(log2_len);
    for (uint32_t r = 0U; r < log2_len; ++r) {
        pt[r] = (((idx >> r) & 1ULL) != 0ULL) ? ExtField::one() : ExtField::zero();
    }
    return pt;
}

ExtField eval_static_terms_on_tree0(const JointMasterTree& static_tree,
                                    std::span<const TableEvalClaimTerm> static_terms,
                                    bool prefer_cuda) {
    if (static_terms.empty()) return ExtField::zero();
    const auto& lay = static_tree.layout();
    ARCHZKP_CHECK(!lay.is_ext);

    ExtField total = ExtField::zero();
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        struct StaticColGroup {
            size_t col_offset = 0ULL;
            uint32_t active_bits = 0U;
            std::vector<ExtField> active_pt;
            std::vector<ExtField> row_weights;
            std::vector<ExtField> out_dots;
        };
        struct SmallStaticEval {
            uint32_t table_id = 0U;
            std::vector<ExtField> point;
            ExtField coeff = ExtField::zero();
        };
        std::vector<StaticColGroup> groups;
        std::vector<SmallStaticEval> small_dedup;
        const size_t m_rows = static_cast<size_t>(lay.m_rows);

        for (const auto& tm : static_terms) {
            ARCHZKP_CHECK(tm.tree_idx == 0U && tm.table_id < lay.tables.size());
            if (tm.coeff.is_zero()) continue;
            const auto& ent = lay.tables[tm.table_id];
            ARCHZKP_CHECK(tm.point.size() == ent.log2_elems);
            // Single-row small static tables (< k_data) live in row 0..1: evaluate directly via
            // deduped parallel eval_table_mle (< 0.5 ms) instead of sweeping all 1,024 ST_W rows on GPU!
            if (ent.num_elems < lay.k_data) {
                bool merged = false;
                for (auto& e : small_dedup) {
                    if (e.table_id == tm.table_id && e.point == tm.point) {
                        e.coeff += tm.coeff;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    small_dedup.push_back(SmallStaticEval{tm.table_id, tm.point, tm.coeff});
                }
                continue;
            }
            const size_t col_off = 0ULL;
            const uint32_t active_bits = lay.log2_k_data;
            const std::span<const ExtField> apt(tm.point.data(), active_bits);
            size_t g_idx = groups.size();
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                if (groups[gi].col_offset == col_off &&
                    groups[gi].active_bits == active_bits &&
                    groups[gi].active_pt.size() == apt.size() &&
                    std::equal(apt.begin(), apt.end(), groups[gi].active_pt.begin())) {
                    g_idx = gi;
                    break;
                }
            }
            if (g_idx == groups.size()) {
                StaticColGroup g;
                g.col_offset = col_off;
                g.active_bits = active_bits;
                g.active_pt.assign(apt.begin(), apt.end());
                g.row_weights.assign(m_rows, ExtField::zero());
                groups.push_back(std::move(g));
            }
            auto& rw = groups[g_idx].row_weights;
            const auto eq_row = build_eq_table_local(std::span<const ExtField>(tm.point).subspan(lay.log2_k_data));
            ARCHZKP_CHECK(eq_row.size() == ent.num_rows && ent.row_start + ent.num_rows <= m_rows);
            for (size_t r = 0; r < eq_row.size(); ++r) {
                rw[static_cast<size_t>(ent.row_start) + r] += tm.coeff * eq_row[r];
            }
        }

        if (!small_dedup.empty()) {
            for (const auto& e : small_dedup) {
                if (!e.coeff.is_zero()) {
                    total += e.coeff * static_tree.eval_table_mle(e.table_id, e.point);
                }
            }
        }

        if (!groups.empty()) {
            std::vector<cuda::TensorDotQuery> tdq;
            tdq.reserve(groups.size());
            for (auto& g : groups) {
                g.out_dots.assign(m_rows, ExtField::zero());
                tdq.push_back(cuda::TensorDotQuery{g.col_offset, g.active_bits, g.active_pt, g.out_dots});
            }
            cuda::cuda_matrix_row_dots_tensor_batch_fp(
                static_tree.data_fp(), m_rows, static_cast<size_t>(lay.k_data),
                tdq, static_tree.device_data_fp(), static_tree.compact_source());
            for (const auto& g : groups) {
                total += ExtField::dot_n(g.row_weights, g.out_dots);
            }
        }
        return total;
    }
#else
    (void)prefer_cuda;
#endif

    struct CpuEvalEntry {
        uint32_t table_id = 0U;
        std::vector<ExtField> point;
        ExtField coeff = ExtField::zero();
    };
    std::vector<CpuEvalEntry> dedup;
    dedup.reserve(static_terms.size());
    for (const auto& tm : static_terms) {
        ARCHZKP_CHECK(tm.tree_idx == 0U && tm.table_id < lay.tables.size());
        if (tm.coeff.is_zero()) continue;
        bool merged = false;
        for (auto& e : dedup) {
            if (e.table_id == tm.table_id && e.point == tm.point) {
                e.coeff += tm.coeff;
                merged = true;
                break;
            }
        }
        if (!merged) {
            dedup.push_back(CpuEvalEntry{tm.table_id, tm.point, tm.coeff});
        }
    }
    for (const auto& e : dedup) {
        if (!e.coeff.is_zero()) {
            total += e.coeff * static_tree.eval_table_mle(e.table_id, e.point);
        }
    }
    return total;
}

}  // namespace

// ============================================================================
// 10. Public Prover & Standalone CPU Verifier Entrypoints
// ============================================================================

namespace detail {

AuthenticatedTokenizerRef authenticate_tokenizer_for_tier(const TokenizerSpec& tok,
                                                          const TierConfig& tier) {
    authenticate_tokenizer_spec(tok, tier);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    return AuthenticatedTokenizerRef(tok, tier.tier_id);
}

void validate_authenticated_online_io(const AuthenticatedTokenizerRef& auth_tok,
                                      const std::vector<uint32_t>& prompt,
                                      const std::vector<uint32_t>& response,
                                      uint32_t max_new_tokens,
                                      const TierConfig& tier) {
    const TokenizerSpec& tok = auth_tok.tok();
    ARCHZKP_CHECK(auth_tok.tier_id() == tier.tier_id);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    const size_t p_len = prompt.size();
    const size_t r_len = response.size();
    if (r_len < 1U || r_len > max_new_tokens) {
        throw std::invalid_argument("Response length outside [1, max_new_tokens]");
    }
    if (p_len + r_len > tier.T_max) {
        throw std::invalid_argument("prompt_len + response_len exceeds tier T_max");
    }
    for (uint32_t tid : prompt) {
        if (tid >= tok.V_tok || tok.valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid prompt token ID");
        }
    }
    for (size_t i = 0; i < r_len; ++i) {
        const uint32_t tid = response[i];
        if (tid >= tok.V_tok || tok.valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid response token ID");
        }
        if (i + 1 < r_len && tok.is_eos[tid] != 0U) {
            throw std::invalid_argument("Premature EOS token in response");
        }
    }
    const size_t eff_cap = std::min<size_t>(max_new_tokens, static_cast<size_t>(tier.T_max) - p_len);
    if (r_len < eff_cap && tok.is_eos[response.back()] != 1U) {
        throw std::invalid_argument("Early stop response must terminate with EOS token");
    }
}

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
                                                  bool prefer_cuda,
                                                  BatchWitnessBus* disposable_bus_opt) {
    ARCHZKP_CHECK(disposable_bus_opt == nullptr || disposable_bus_opt == &bus);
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
    const TokenizerSpec& tok = auth_tok.tok();
    ARCHZKP_CHECK(auth_tok.tier_id() == model.tier.tier_id);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
        !ct_digest_eq_local(tok.tokenizer_digest, model.tokenizer_digest)) {
        throw std::invalid_argument("prove_online_pools: tokenizer_digest authentication/binding mismatch");
    }
    if (response.empty() || response.size() > model.tier.T_max) {
        throw std::invalid_argument("prove_online_pools: invalid response length");
    }
    validate_authenticated_online_io(auth_tok, prompt, response, static_cast<uint32_t>(response.size()), model.tier);
    if (!ct_digest_eq_local(static_tree.root(), replica_cm.static_master_root)) {
        throw std::invalid_argument("prove_online_pools: static_tree root does not match replica_cm");
    }
    ARCHZKP_CHECK(bus.has_aux_tables);

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);
    ARCHZKP_CHECK(bus.T == sdims.T && bus.K_pad == sdims.K_pad);

    const bool prof_on = archzkp_profile_enabled();
    PoolsProfile prof_obj;
    PoolsProfile* prof_ptr = prof_on ? &prof_obj : nullptr;
    const ScopedActivePoolsProfile prof_scope(prof_ptr);
    std::chrono::steady_clock::time_point pools_t0{};
    if (prof_on) pools_t0 = std::chrono::steady_clock::now();

    const auto plan = OnlinePoolPlan::build(model.tier, tok_dims, sdims, replica_cm.max_openings, regime);

    ProverPcsSession pcs(regime, session_seed, prefer_cuda);
    const uint32_t tid0 = pcs.register_tree(&static_tree, &tr);
    ARCHZKP_CHECK(tid0 == 0U);

    size_t tree1_device_budget = 0;
    size_t tree1_merkle_reserve = 0;
    size_t post_fold_workspace = 0;
    uint64_t cache_peak_vram = 0;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        std::chrono::steady_clock::time_point r0{};
        if (prof_on) r0 = std::chrono::steady_clock::now();
        size_t reclaimable_st_w_bytes = 0;
        size_t st_w_host_bytes = 0;
        auto inspect_st_w_residency = [&]() {
            reclaimable_st_w_bytes = 0;
            st_w_host_bytes = 0;
            if (const auto* source = static_tree.compact_source()) {
                const auto& layout = static_tree.layout();
                if (ST_W < layout.tables.size()) {
                    const auto& weight = layout.tables[ST_W];
                    const size_t off = weight.row_start * layout.k_data + weight.col_start;
                    const auto read = source->lock_device_segments_in_range(off, weight.num_elems);
                    const auto segments = read.segments();
                    if (segments.size() == 1) {
                        st_w_host_bytes = segments.front().bytes.size();
                        if (segments.front().device_bytes != nullptr) {
                            reclaimable_st_w_bytes = st_w_host_bytes;
                        }
                    }
                }
            }
        };
        inspect_st_w_residency();
        auto residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
        // Self-healing safety net: if ST_W was evicted by an earlier tighter workload and free VRAM
        // now comfortably fits ST_W + Tree 1 + post-fold workspace + Tree 1 Half-Merkle, re-promote once.
        if (reclaimable_st_w_bytes == 0 && st_w_host_bytes != 0) {
            const size_t co_headroom = residency.native_bytes + residency.post_fold_workspace +
                                       residency.merkle_keep_bytes + (2ULL << 30U);
            if (cuda::cuda_pools_free_vram_bytes() >= st_w_host_bytes + co_headroom &&
                static_tree.try_promote_compact_to_device(co_headroom)) {
                inspect_st_w_residency();
                residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
            }
        }
        if (residency.device_budget < residency.native_bytes || residency.evict_weights_before_pack) {
            release_gpu_arena();
            cuda::cuda_iop_release_device_scratch();
            cuda::cuda_pools_release_device_scratch();
            residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
        }
        if (residency.evict_weights_before_pack) {
            const_cast<JointMasterTree&>(static_tree).release_compact_device_cache();
        } else if (reclaimable_st_w_bytes != 0) {
            post_fold_workspace = residency.post_fold_workspace;
        }
        tree1_device_budget = residency.device_budget;
        tree1_merkle_reserve = residency.post_fold_workspace;
        cache_peak_vram = residency.iop_workspace;
        if (prof_on) {
            prof_obj.residency_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - r0).count();
        }
    }
#endif
    const auto model_desc = detail::get_or_build_pools_model_descriptors(
        model, sdims.T, &replica_cm.static_master_root, &static_tree);

    // Commit & register Tree 1 (Jagged-packed online witnesses + unified T_u16 multiplicities + periodic mask!)
    auto t1_out = build_and_commit_tree1(
        model, tok, bus, prompt, response, plan, online_prf_seed, prefer_cuda, disposable_bus_opt,
        tree1_device_budget, tree1_merkle_reserve, model_desc.get(), prof_ptr);
    const uint32_t tid1 = pcs.register_tree(&t1_out.tree1, &tr);
    ARCHZKP_CHECK(tid1 == 1U);

    OnlinePoolsProof prf;
    prf.tree1_root = t1_out.tree1.root();
    prf.zc_proofs.resize(NUM_ONLINE_ZEROCHECKS);
    prf.logup_proofs.resize(NUM_ONLINE_LOGUPS);

    JaggedTreeClaimSink t1_sink = JaggedTreeClaimSink::create(1U, plan.jagged_t1, &t1_out.tree1);
    const Tree1JaggedAliases t1_aliases = configure_tree1_jagged_sink(t1_sink, tok_dims, sdims, plan);

#if defined(ARCHZKP_CUDA_ENABLED)
    struct GpuScratchGuard {
        bool active = false;
        ~GpuScratchGuard() {
            if (active) {
                cuda::cuda_iop_release_scratch();
                cuda::cuda_pools_release_scratch();
            }
        }
    } gpu_scratch_guard;
    cuda::ScopedGpuTreeDataCache gpu_tree_cache;
    auto occupied_prefix_len = [](const JointMatrixLayout& lay, size_t total_len) -> size_t {
        size_t max_end = 0ULL;
        for (const auto& tb : lay.tables) {
            const size_t end = static_cast<size_t>(tb.row_start * lay.k_data + tb.col_start + tb.num_elems);
            if (end > max_end) max_end = end;
        }
        return std::min(max_end, total_len);
    };
    if (prefer_cuda && is_cuda_available()) {
        gpu_scratch_guard.active = true;
        if (static_tree.device_data_fp() != nullptr) {
            const auto& lay = static_tree.layout();
            const auto dense = static_tree.try_dense_fp_range(0, lay.m_rows * lay.k_data);
            gpu_tree_cache.register_external_fp(dense, static_tree.device_data_fp());
        }
        if (!t1_out.tree1.has_compact_source()) {
            const auto& lay = t1_out.tree1.layout();
            const auto dense = t1_out.tree1.try_dense_fp_range(0, lay.m_rows * lay.k_data);
            if (t1_out.tree1.device_data_fp() != nullptr) {
                gpu_tree_cache.register_external_fp(dense, t1_out.tree1.device_data_fp());
            } else if (!dense.empty()) {
                (void)gpu_tree_cache.try_cache_fp(
                    dense.first(plan.jagged_t1.total_packed_elems), cache_peak_vram);
            }
        }
    }
#endif

    // Run pre-Tree-2 ZeroChecks (ZC[12], ZC[13], ZC[15], ZC[16]) to fix LogUp* evaluation endpoints BEFORE Tree 2!
    const auto fn_targets = run_pre_tree2_fn_zcs<true>(
        model.tier, sdims, plan, pcs, t1_sink, tr, prf, &bus
#if defined(ARCHZKP_CUDA_ENABLED)
        , &t1_out.fn_planes
#endif
        , prof_ptr
    );
#if defined(ARCHZKP_CUDA_ENABLED)
    t1_out.fn_planes = {};
    // Release dangling IOP device scratch (e.g. ~13 GiB d_arena from ZC[13]) BEFORE Tree 2/3 build & LogUp*
    // pushforward ONLY when free VRAM headroom is tight (< 36 GiB), while retaining 64 MiB pinned h_stage[2]
    // to avoid cudaFreeHost/cudaMallocHost driver overhead!
    if (prefer_cuda && is_cuda_available() &&
        static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes()) < (36ULL << 30)) {
        release_gpu_arena();
        cuda::cuda_iop_release_device_scratch();
    }
#endif
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->c_raw);
        release_vec(disposable_bus_opt->s_raw);
        release_vec(disposable_bus_opt->m_max);
        release_vec(disposable_bus_opt->raw_exp);
#if defined(__linux__)
        if (host_memory_tight_for_trim(sdims.T)) {
            detail::HugepageExtentPool::instance().trim_free_extents();
        }
#endif
    }

    // Squeeze Round-1 challenges (including LogUp* beta_fn) AFTER Tree 1 & pre-Tree-2 endpoints are absorbed!
    auto ch = OnlineRoundChallenges::squeeze_round1(model.tier, tok_dims, sdims, tr);

    // Commit & register Tree 2 (including T2_M_FN_PUSH) -> squeeze Round-2 -> commit & register Tree 3
    auto t23_out = build_and_commit_tree2_and_tree3(
        model, tok, static_tree, t1_out.tree1, bus, t1_out.z_logit_k_i32, plan, t1_sink, t1_aliases, fn_targets,
        ch, online_prf_seed, pcs, tr, prefer_cuda, disposable_bus_opt, cache_peak_vram, post_fold_workspace,
        *model_desc, prof_ptr);
    t1_out.z_logit_k_i32.clear();
    t1_out.z_logit_k_i32.shrink_to_fit();

    // Immediately release disposable BatchWitnessBus (-11..42 GiB Host RAM!) before IOP/PCS phases,
    // retaining only Q_hat & K_attn (zero-copy move when RAM is plentiful, parallel copy + trim when tight).
    RetainedI32Buf q_hat_retained;
    RetainedI32Buf k_attn_retained;
    std::span<const int32_t> q_hat_sp = bus.Q_hat;
    std::span<const int32_t> k_attn_sp = bus.K_attn;
    if (disposable_bus_opt != nullptr) {
        std::chrono::steady_clock::time_point br0{};
        if (prof_on) br0 = std::chrono::steady_clock::now();
        const bool tight_ram = host_memory_tight_for_trim(sdims.T);
        q_hat_retained.retain_from(disposable_bus_opt->Q_hat, tight_ram);
        k_attn_retained.retain_from(disposable_bus_opt->K_attn, tight_ram);
        *disposable_bus_opt = BatchWitnessBus{};
        if (tight_ram) {
#if defined(__linux__)
            detail::HugepageExtentPool::instance().trim_free_extents();
#endif
            trim_host_heap();
        }
        q_hat_sp = q_hat_retained.span();
        k_attn_sp = k_attn_retained.span();
        if (prof_on) {
            prof_obj.bus_release_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - br0).count();
        }
    }

    prf.tree2_root = t23_out.tree2.root();
    prf.tree3_root = t23_out.tree3.root();

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        const auto t2_ext = t23_out.tree2.data_ext();
        if (t23_out.tree2.device_data_ext() != nullptr) {
            gpu_tree_cache.register_external_ext(t2_ext, t23_out.tree2.device_data_ext());
        } else if (!t23_out.mm_bars.has_mm_bars()) {
            (void)gpu_tree_cache.try_cache_ext(
                t2_ext.subspan(0, occupied_prefix_len(t23_out.tree2.layout(), t2_ext.size())), cache_peak_vram);
        }
        const auto t3_ext = t23_out.tree3.data_ext();
        if (t23_out.tree3.device_data_ext() != nullptr) {
            gpu_tree_cache.register_external_ext(t3_ext, t23_out.tree3.device_data_ext());
        } else {
            (void)gpu_tree_cache.try_cache_ext(
                t3_ext.subspan(0, occupied_prefix_len(t23_out.tree3.layout(), t3_ext.size())), cache_peak_vram);
        }
    }
#endif

    run_online_constraints<true>(
        model.tier, tok, sdims, plan, ch, prompt, response, pcs, t1_sink, t1_aliases, fn_targets,
        tr, prf, &t23_out.tree2, q_hat_sp, k_attn_sp,
        (disposable_bus_opt != nullptr) ? &q_hat_retained : nullptr,
        (disposable_bus_opt != nullptr) ? &k_attn_retained : nullptr
#if defined(ARCHZKP_CUDA_ENABLED)
        ,
        &gpu_tree_cache, &t23_out.mm_bars, &t1_out.tree1
#endif
        , prof_ptr
    );

    if (prof_on) {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pools_t0).count();
        print_pools_profile("single", model.tier.tier_id, sdims.T, -1, prof_obj, total_ms);
    }

    return prf;
}

void verify_online_pools_authenticated(const PublicStaticCommitment& replica_cm,
                                       const AuthenticatedTokenizerRef& auth_tok,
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
    const TokenizerSpec& tok = auth_tok.tok();
    ARCHZKP_CHECK(auth_tok.tier_id() == tier.tier_id);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
        throw std::runtime_error("verify_online_pools: tokenizer_digest authentication/binding mismatch");
    }
    if (response.empty() || response.size() > tier.T_max) {
        throw std::runtime_error("verify_online_pools: invalid response length");
    }
    const uint32_t eff_max_new = max_new_tokens_opt.value_or(static_cast<uint32_t>(response.size()));
    validate_authenticated_online_io(auth_tok, prompt, response, eff_max_new, tier);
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

    JaggedTreeClaimSink t1_sink = JaggedTreeClaimSink::create(1U, plan.jagged_t1, nullptr);
    const Tree1JaggedAliases t1_aliases = configure_tree1_jagged_sink(t1_sink, tok_dims, sdims, plan);

    OnlinePoolsProof& prf_ref = const_cast<OnlinePoolsProof&>(proof);
    const auto fn_targets = run_pre_tree2_fn_zcs<false>(
        tier, sdims, plan, pcs, t1_sink, tr, prf_ref, nullptr);

    auto ch = OnlineRoundChallenges::squeeze_round1(tier, tok_dims, sdims, tr);

    const uint32_t tid2 = pcs.register_tree(MasterTreeCommitment{plan.tree2_layout, proof.tree2_root}, &tr);
    ARCHZKP_CHECK(tid2 == 2U);

    ch.squeeze_round2(tier, tr);

    const uint32_t tid3 = pcs.register_tree(MasterTreeCommitment{plan.tree3_layout, proof.tree3_root}, &tr);
    ARCHZKP_CHECK(tid3 == 3U);

    run_online_constraints<false, true>(
        tier, tok, sdims, plan, ch, prompt, response, pcs, t1_sink, t1_aliases, fn_targets,
        tr, prf_ref, nullptr, {}, {}, nullptr, nullptr);
}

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
    bool prefer_cuda,
    BatchWitnessBus* disposable_bus_opt) {
    ARCHZKP_CHECK(disposable_bus_opt == nullptr || disposable_bus_opt == &bus);
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::invalid_argument(
            "prove_online_pools_batch_stage_a: direct online proving on sealed master C_{M,0} is forbidden");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: replica_cm.max_openings must be >= 2");
    }
    if (replica_cm.tier_id != model.tier.tier_id) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: replica_cm.tier_id mismatch");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: replica_cm regime/pow_bits mismatch");
    }
    const TokenizerSpec& tok = auth_tok.tok();
    ARCHZKP_CHECK(auth_tok.tier_id() == model.tier.tier_id);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
        !ct_digest_eq_local(tok.tokenizer_digest, model.tokenizer_digest)) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: tokenizer_digest mismatch");
    }
    if (response.empty() || response.size() > model.tier.T_max) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: invalid response length");
    }
    validate_authenticated_online_io(auth_tok, prompt, response, static_cast<uint32_t>(response.size()), model.tier);
    if (!ct_digest_eq_local(static_tree.root(), replica_cm.static_master_root)) {
        throw std::invalid_argument("prove_online_pools_batch_stage_a: static_tree root mismatch");
    }
    ARCHZKP_CHECK(bus.has_aux_tables);
    const auto& bridge_layout = bridge_tree.layout();
    ARCHZKP_CHECK(bridge_layout.is_ext && bridge_layout.tables.size() == 1U &&
                  !bridge_layout.has_periodic_mask &&
                  static_cast<uint64_t>(batch_idx) < bridge_layout.tables[0].num_elems);

    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);
    ARCHZKP_CHECK(bus.T == sdims.T && bus.K_pad == sdims.K_pad);

    const bool prof_on = archzkp_profile_enabled();
    PoolsProfile prof_obj;
    PoolsProfile* prof_ptr = prof_on ? &prof_obj : nullptr;
    const ScopedActivePoolsProfile prof_scope(prof_ptr);
    std::chrono::steady_clock::time_point pools_t0{};
    if (prof_on) pools_t0 = std::chrono::steady_clock::now();

    const auto plan = OnlinePoolPlan::build(model.tier, tok_dims, sdims, replica_cm.max_openings, regime);

    // Collector session registers [0]=Tree 0, [1]=Tree 1^(b), [2]=Tree 2^(b), [3]=Tree 3^(b)
    // so all 24 ZCs, 10 LogUps, LogUp*, and Jagged Reduction run identically without finalizing Tree 0 here.
    ProverPcsSession collector_pcs(regime, session_seed_b, prefer_cuda);
    const uint32_t tid0 = collector_pcs.register_tree(&static_tree, &tr_b);
    ARCHZKP_CHECK(tid0 == 0U);

    size_t tree1_device_budget = 0;
    size_t tree1_merkle_reserve = 0;
    size_t post_fold_workspace = 0;
    uint64_t cache_peak_vram = 0;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        std::chrono::steady_clock::time_point r0{};
        if (prof_on) r0 = std::chrono::steady_clock::now();
        size_t reclaimable_st_w_bytes = 0;
        size_t st_w_host_bytes = 0;
        auto inspect_st_w_residency = [&]() {
            reclaimable_st_w_bytes = 0;
            st_w_host_bytes = 0;
            if (const auto* source = static_tree.compact_source()) {
                const auto& layout = static_tree.layout();
                if (ST_W < layout.tables.size()) {
                    const auto& weight = layout.tables[ST_W];
                    const size_t off = weight.row_start * layout.k_data + weight.col_start;
                    const auto read = source->lock_device_segments_in_range(off, weight.num_elems);
                    const auto segments = read.segments();
                    if (segments.size() == 1) {
                        st_w_host_bytes = segments.front().bytes.size();
                        if (segments.front().device_bytes != nullptr) {
                            reclaimable_st_w_bytes = st_w_host_bytes;
                        }
                    }
                }
            }
        };
        inspect_st_w_residency();
        auto residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
        // Self-healing safety net: if ST_W was evicted by an earlier tighter workload and free VRAM
        // now comfortably fits ST_W + Tree 1 + post-fold workspace + Tree 1 Half-Merkle, re-promote once.
        if (reclaimable_st_w_bytes == 0 && st_w_host_bytes != 0) {
            const size_t co_headroom = residency.native_bytes + residency.post_fold_workspace +
                                       residency.merkle_keep_bytes + (2ULL << 30U);
            if (cuda::cuda_pools_free_vram_bytes() >= st_w_host_bytes + co_headroom &&
                static_tree.try_promote_compact_to_device(co_headroom)) {
                inspect_st_w_residency();
                residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
            }
        }
        if (residency.device_budget < residency.native_bytes || residency.evict_weights_before_pack) {
            release_gpu_arena();
            cuda::cuda_iop_release_device_scratch();
            cuda::cuda_pools_release_device_scratch();
            residency = cuda::cuda_plan_tree1_residency(model.tier, sdims.T, plan, regime, reclaimable_st_w_bytes);
        }
        if (residency.evict_weights_before_pack) {
            const_cast<JointMasterTree&>(static_tree).release_compact_device_cache();
        } else if (reclaimable_st_w_bytes != 0) {
            post_fold_workspace = residency.post_fold_workspace;
        }
        tree1_device_budget = residency.device_budget;
        tree1_merkle_reserve = residency.post_fold_workspace;
        cache_peak_vram = residency.iop_workspace;
        if (prof_on) {
            prof_obj.residency_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - r0).count();
        }
    }
#endif

    const auto model_desc = detail::get_or_build_pools_model_descriptors(
        model, sdims.T, &replica_cm.static_master_root, &static_tree);

    auto t1_out = build_and_commit_tree1(
        model, tok, bus, prompt, response, plan, online_prf_seed_b, prefer_cuda, disposable_bus_opt,
        tree1_device_budget, tree1_merkle_reserve, model_desc.get(), prof_ptr);
    const uint32_t tid1 = collector_pcs.register_tree(&t1_out.tree1, &tr_b);
    ARCHZKP_CHECK(tid1 == 1U);

    BatchStageAProverOutput out;
    auto& prf = out.proof;
    prf.tree1_root = t1_out.tree1.root();
    prf.zc_proofs.resize(NUM_ONLINE_ZEROCHECKS);
    prf.logup_proofs.resize(NUM_ONLINE_LOGUPS);

    JaggedTreeClaimSink t1_sink = JaggedTreeClaimSink::create(1U, plan.jagged_t1, &t1_out.tree1);
    const Tree1JaggedAliases t1_aliases = configure_tree1_jagged_sink(t1_sink, tok_dims, sdims, plan);

#if defined(ARCHZKP_CUDA_ENABLED)
    struct GpuScratchGuard {
        bool active = false;
        ~GpuScratchGuard() {
            if (active) {
                cuda::cuda_iop_release_scratch();
                cuda::cuda_pools_release_scratch();
            }
        }
    } gpu_scratch_guard;
    cuda::ScopedGpuTreeDataCache gpu_tree_cache;
    auto occupied_prefix_len = [](const JointMatrixLayout& lay, size_t total_len) -> size_t {
        size_t max_end = 0ULL;
        for (const auto& tb : lay.tables) {
            const size_t end = static_cast<size_t>(tb.row_start * lay.k_data + tb.col_start + tb.num_elems);
            if (end > max_end) max_end = end;
        }
        return std::min(max_end, total_len);
    };
    if (prefer_cuda && is_cuda_available()) {
        gpu_scratch_guard.active = true;
        if (static_tree.device_data_fp() != nullptr) {
            const auto& lay = static_tree.layout();
            const auto dense = static_tree.try_dense_fp_range(0, lay.m_rows * lay.k_data);
            gpu_tree_cache.register_external_fp(dense, static_tree.device_data_fp());
        }
        if (!t1_out.tree1.has_compact_source()) {
            const auto& lay = t1_out.tree1.layout();
            const auto dense = t1_out.tree1.try_dense_fp_range(0, lay.m_rows * lay.k_data);
            if (t1_out.tree1.device_data_fp() != nullptr) {
                gpu_tree_cache.register_external_fp(dense, t1_out.tree1.device_data_fp());
            } else if (!dense.empty()) {
                (void)gpu_tree_cache.try_cache_fp(
                    dense.first(plan.jagged_t1.total_packed_elems), cache_peak_vram);
            }
        }
    }
#endif

    const auto fn_targets = run_pre_tree2_fn_zcs<true>(
        model.tier, sdims, plan, collector_pcs, t1_sink, tr_b, prf, &bus
#if defined(ARCHZKP_CUDA_ENABLED)
        , &t1_out.fn_planes
#endif
        , prof_ptr
    );
#if defined(ARCHZKP_CUDA_ENABLED)
    t1_out.fn_planes = {};
    if (prefer_cuda && is_cuda_available() &&
        static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes()) < (36ULL << 30)) {
        release_gpu_arena();
        cuda::cuda_iop_release_device_scratch();
    }
#endif
    if (disposable_bus_opt != nullptr) {
        release_vec(disposable_bus_opt->c_raw);
        release_vec(disposable_bus_opt->s_raw);
        release_vec(disposable_bus_opt->m_max);
        release_vec(disposable_bus_opt->raw_exp);
#if defined(__linux__)
        if (host_memory_tight_for_trim(sdims.T)) {
            detail::HugepageExtentPool::instance().trim_free_extents();
        }
#endif
    }

    auto ch = OnlineRoundChallenges::squeeze_round1(model.tier, tok_dims, sdims, tr_b);

    auto t23_out = build_and_commit_tree2_and_tree3(
        model, tok, static_tree, t1_out.tree1, bus, t1_out.z_logit_k_i32, plan, t1_sink, t1_aliases, fn_targets,
        ch, online_prf_seed_b, collector_pcs, tr_b, prefer_cuda, disposable_bus_opt, cache_peak_vram,
        post_fold_workspace, *model_desc, prof_ptr);
    t1_out.z_logit_k_i32.clear();
    t1_out.z_logit_k_i32.shrink_to_fit();

    RetainedI32Buf q_hat_retained;
    RetainedI32Buf k_attn_retained;
    std::span<const int32_t> q_hat_sp = bus.Q_hat;
    std::span<const int32_t> k_attn_sp = bus.K_attn;
    if (disposable_bus_opt != nullptr) {
        std::chrono::steady_clock::time_point br0{};
        if (prof_on) br0 = std::chrono::steady_clock::now();
        const bool tight_ram = host_memory_tight_for_trim(sdims.T);
        q_hat_retained.retain_from(disposable_bus_opt->Q_hat, tight_ram);
        k_attn_retained.retain_from(disposable_bus_opt->K_attn, tight_ram);
        *disposable_bus_opt = BatchWitnessBus{};
        if (tight_ram) {
#if defined(__linux__)
            detail::HugepageExtentPool::instance().trim_free_extents();
#endif
            trim_host_heap();
        }
        q_hat_sp = q_hat_retained.span();
        k_attn_sp = k_attn_retained.span();
        if (prof_on) {
            prof_obj.bus_release_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - br0).count();
        }
    }

    prf.tree2_root = t23_out.tree2.root();
    prf.tree3_root = t23_out.tree3.root();

#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available()) {
        const auto t2_ext = t23_out.tree2.data_ext();
        if (t23_out.tree2.device_data_ext() != nullptr) {
            gpu_tree_cache.register_external_ext(t2_ext, t23_out.tree2.device_data_ext());
        } else if (!t23_out.mm_bars.has_mm_bars()) {
            (void)gpu_tree_cache.try_cache_ext(
                t2_ext.subspan(0, occupied_prefix_len(t23_out.tree2.layout(), t2_ext.size())), cache_peak_vram);
        }
        const auto t3_ext = t23_out.tree3.data_ext();
        if (t23_out.tree3.device_data_ext() != nullptr) {
            gpu_tree_cache.register_external_ext(t3_ext, t23_out.tree3.device_data_ext());
        } else {
            (void)gpu_tree_cache.try_cache_ext(
                t3_ext.subspan(0, occupied_prefix_len(t23_out.tree3.layout(), t3_ext.size())), cache_peak_vram);
        }
    }
#endif

    // Run all 24 ZCs + 10 LogUps + LogUp* + Tree 1 Jagged Reduction WITHOUT finalizing collector_pcs!
    run_online_constraints<true, false>(
        model.tier, tok, sdims, plan, ch, prompt, response, collector_pcs, t1_sink, t1_aliases, fn_targets,
        tr_b, prf, &t23_out.tree2, q_hat_sp, k_attn_sp,
        (disposable_bus_opt != nullptr) ? &q_hat_retained : nullptr,
        (disposable_bus_opt != nullptr) ? &k_attn_retained : nullptr
#if defined(ARCHZKP_CUDA_ENABLED)
        ,
        &gpu_tree_cache, &t23_out.mm_bars, &t1_out.tree1
#endif
        , prof_ptr
    );

    // Split all collected IOP LinearForms into online_lf (Trees 1..3 + masks) and static_terms (Tree 0)
    // using Fiat-Shamir challenge beta_fold squeezed after absorbing every LinearForm!
    const auto& all_lfs = collector_pcs.claims();
    tr_b.absorb_u64("bat_a/num_lfs", all_lfs.size());
    for (size_t m = 0; m < all_lfs.size(); ++m) {
        ARCHZKP_CHECK(all_lfs[m].bilinear_terms.empty());
        absorb_linear_form(tr_b, "bat_a/lf" + std::to_string(m), all_lfs[m]);
    }
    const ExtField beta_fold = squeeze_ext_nonzero_local(tr_b, "bat_a/beta_fold");

    LinearForm online_lf;
    ExtField beta_pow = ExtField::one();
    for (const auto& lf : all_lfs) {
        online_lf.add_const(beta_pow * lf.const_term);
        for (const auto& [slot, coeff] : lf.mask_terms) {
            online_lf.add_mask(slot, beta_pow * coeff);
        }
        for (const auto& tm : lf.table_terms) {
            const ExtField sc = beta_pow * tm.coeff;
            if (sc.is_zero()) continue;
            if (tm.tree_idx == 0U) {
                out.static_terms.push_back(TableEvalClaimTerm{0U, tm.table_id, tm.point, sc});
            } else {
                ARCHZKP_CHECK(tm.tree_idx >= 1U && tm.tree_idx <= 3U);
                online_lf.add_table_eval(tm.tree_idx - 1U, tm.table_id, tm.point, sc);
            }
        }
        beta_pow *= beta_fold;
    }

    // Evaluate true scalar S_0^(b) on Tree 0, blind with M_bridge[b], absorb shown_0, and bind T_bridge!
    std::chrono::steady_clock::time_point se0{};
    if (prof_on) se0 = std::chrono::steady_clock::now();
    const ExtField s_0 = eval_static_terms_on_tree0(static_tree, out.static_terms, prefer_cuda);
    if (prof_on) {
        prof_obj.static_eval_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - se0).count();
    }
    prf.shown_0 = s_0 + m_bridge_b;
    tr_b.absorb_ext("bat_a/shown_0", prf.shown_0);

    const uint32_t log2_k_bridge = bridge_layout.tables[0].log2_elems;
    online_lf.add_const(prf.shown_0);
    online_lf.add_table_eval(3U /*T_bridge*/, 0U, corner_point_local(batch_idx, log2_k_bridge), -ExtField::one());

    // Open ONLY online trees [0]=Tree 1^(b), [1]=Tree 2^(b), [2]=Tree 3^(b), [3]=T_bridge!
    std::chrono::steady_clock::time_point po0{};
    if (prof_on) po0 = std::chrono::steady_clock::now();
    ProverPcsSession online_pcs_b(regime, session_seed_b, prefer_cuda);
    ARCHZKP_CHECK(online_pcs_b.register_tree(&t1_out.tree1, &tr_b) == 0U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(&t23_out.tree2, &tr_b) == 1U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(&t23_out.tree3, &tr_b) == 2U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(&bridge_tree, &tr_b) == 3U);
    const uint32_t base_slot = online_pcs_b.alloc_mask_slots(collector_pcs.used_mask_slots());
    ARCHZKP_CHECK(base_slot == 0U);
    online_pcs_b.add_claim(std::move(online_lf));
    prf.online_pcs_proof = online_pcs_b.finalize_and_prove(tr_b);
    if (prof_on) {
        prof_obj.pcs_open_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - po0).count();
    }

    tr_b.absorb_u64("bat_a/end", 1ULL);
    out.end_digest = tr_b.state();
    if (prof_on) {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pools_t0).count();
        print_pools_profile("batch_stage_a", model.tier.tier_id, sdims.T, static_cast<int>(batch_idx),
                            prof_obj, total_ms);
    }
    return out;
}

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
    std::optional<uint32_t> max_new_tokens_opt) {
    replica_cm.validate();
    if (!replica_cm.is_replica) {
        throw std::runtime_error(
            "verify_online_pools_batch_stage_a: rejecting direct online verification on sealed master C_{M,0}");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::runtime_error("verify_online_pools_batch_stage_a: rejecting replica_cm with max_openings < 2");
    }
    if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("verify_online_pools_batch_stage_a: replica_cm regime/pow_bits mismatch");
    }
    const TierConfig tier = TierConfig::get(replica_cm.tier_id);
    const TokenizerSpec& tok = auth_tok.tok();
    ARCHZKP_CHECK(auth_tok.tier_id() == tier.tier_id);
    ARCHZKP_CHECK(tok.V_tok <= tok.valid_vocab.size() && tok.V_tok <= tok.is_eos.size());
    if (!ct_digest_eq_local(tok.tokenizer_digest, replica_cm.tokenizer_digest)) {
        throw std::runtime_error("verify_online_pools_batch_stage_a: tokenizer_digest mismatch");
    }
    if (response.empty() || response.size() > tier.T_max) {
        throw std::runtime_error("verify_online_pools_batch_stage_a: invalid response length");
    }
    const uint32_t eff_max_new = max_new_tokens_opt.value_or(static_cast<uint32_t>(response.size()));
    validate_authenticated_online_io(auth_tok, prompt, response, eff_max_new, tier);
    const auto tok_dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);

    if (proof.zc_proofs.size() != NUM_ONLINE_ZEROCHECKS) {
        throw std::runtime_error("Verifier: BatchStageAProof zc_proofs count mismatch");
    }
    if (proof.logup_proofs.size() != NUM_ONLINE_LOGUPS) {
        throw std::runtime_error("Verifier: BatchStageAProof logup_proofs count mismatch");
    }
    ARCHZKP_CHECK(bridge_comm.layout.is_ext && bridge_comm.layout.tables.size() == 1U &&
                  !bridge_comm.layout.has_periodic_mask &&
                  static_cast<uint64_t>(batch_idx) < bridge_comm.layout.tables[0].num_elems);

    const auto plan = OnlinePoolPlan::build(tier, tok_dims, sdims, replica_cm.max_openings, regime);

    VerifierPcsSession collector_pcs(regime);
    ARCHZKP_CHECK(collector_pcs.register_tree(replica_cm.to_master_tree_commitment(regime), &tr_b) == 0U);
    const MasterTreeCommitment t1_comm{plan.tree1_layout, proof.tree1_root};
    ARCHZKP_CHECK(collector_pcs.register_tree(t1_comm, &tr_b) == 1U);

    JaggedTreeClaimSink t1_sink = JaggedTreeClaimSink::create(1U, plan.jagged_t1, nullptr);
    const Tree1JaggedAliases t1_aliases = configure_tree1_jagged_sink(t1_sink, tok_dims, sdims, plan);

    BatchStageAProof& prf_ref = const_cast<BatchStageAProof&>(proof);
    const auto fn_targets = run_pre_tree2_fn_zcs<false>(
        tier, sdims, plan, collector_pcs, t1_sink, tr_b, prf_ref, nullptr);

    auto ch = OnlineRoundChallenges::squeeze_round1(tier, tok_dims, sdims, tr_b);

    const MasterTreeCommitment t2_comm{plan.tree2_layout, proof.tree2_root};
    ARCHZKP_CHECK(collector_pcs.register_tree(t2_comm, &tr_b) == 2U);

    ch.squeeze_round2(tier, tr_b);

    const MasterTreeCommitment t3_comm{plan.tree3_layout, proof.tree3_root};
    ARCHZKP_CHECK(collector_pcs.register_tree(t3_comm, &tr_b) == 3U);

    run_online_constraints<false, false>(
        tier, tok, sdims, plan, ch, prompt, response, collector_pcs, t1_sink, t1_aliases, fn_targets,
        tr_b, prf_ref, nullptr, {}, {}, nullptr, nullptr);

    const auto& all_lfs = collector_pcs.claims();
    tr_b.absorb_u64("bat_a/num_lfs", all_lfs.size());
    for (size_t m = 0; m < all_lfs.size(); ++m) {
        if (!all_lfs[m].bilinear_terms.empty()) {
            throw std::runtime_error("Verifier: unexpected bilinear_terms in Stage-A claim");
        }
        absorb_linear_form(tr_b, "bat_a/lf" + std::to_string(m), all_lfs[m]);
    }
    const ExtField beta_fold = squeeze_ext_nonzero_local(tr_b, "bat_a/beta_fold");

    BatchStageAVerifierOutput out;
    LinearForm online_lf;
    ExtField beta_pow = ExtField::one();
    for (const auto& lf : all_lfs) {
        online_lf.add_const(beta_pow * lf.const_term);
        for (const auto& [slot, coeff] : lf.mask_terms) {
            online_lf.add_mask(slot, beta_pow * coeff);
        }
        for (const auto& tm : lf.table_terms) {
            const ExtField sc = beta_pow * tm.coeff;
            if (sc.is_zero()) continue;
            if (tm.tree_idx == 0U) {
                out.static_terms.push_back(TableEvalClaimTerm{0U, tm.table_id, tm.point, sc});
            } else {
                if (tm.tree_idx < 1U || tm.tree_idx > 3U) {
                    throw std::runtime_error("Verifier: invalid tree_idx in Stage-A claim");
                }
                online_lf.add_table_eval(tm.tree_idx - 1U, tm.table_id, tm.point, sc);
            }
        }
        beta_pow *= beta_fold;
    }

    tr_b.absorb_ext("bat_a/shown_0", proof.shown_0);

    const uint32_t log2_k_bridge = bridge_comm.layout.tables[0].log2_elems;
    online_lf.add_const(proof.shown_0);
    online_lf.add_table_eval(3U /*T_bridge*/, 0U, corner_point_local(batch_idx, log2_k_bridge), -ExtField::one());

    VerifierPcsSession online_pcs_b(regime);
    ARCHZKP_CHECK(online_pcs_b.register_tree(t1_comm, &tr_b) == 0U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(t2_comm, &tr_b) == 1U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(t3_comm, &tr_b) == 2U);
    ARCHZKP_CHECK(online_pcs_b.register_tree(bridge_comm, &tr_b) == 3U);
    const uint32_t base_slot = online_pcs_b.alloc_mask_slots(collector_pcs.used_mask_slots());
    ARCHZKP_CHECK(base_slot == 0U);
    online_pcs_b.add_claim(std::move(online_lf));
    online_pcs_b.finalize_and_verify(proof.online_pcs_proof, tr_b);

    tr_b.absorb_u64("bat_a/end", 1ULL);
    out.end_digest = tr_b.state();
    return out;
}

}  // namespace detail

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
                                    bool prefer_cuda,
                                    BatchWitnessBus* disposable_bus_opt) {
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
    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, model.tier);
    return detail::prove_online_pools_authenticated(
        model, auth_tok, static_tree, replica_cm, bus, prompt, response,
        regime, online_prf_seed, session_seed, tr, prefer_cuda, disposable_bus_opt);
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
    const auto auth_tok = detail::authenticate_tokenizer_for_tier(tok, tier);
    detail::verify_online_pools_authenticated(
        replica_cm, auth_tok, prompt, response, proof, regime, tr, max_new_tokens_opt);
}

}  // namespace archzkp
