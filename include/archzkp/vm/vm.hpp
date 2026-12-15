#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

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

    struct WPackedMmapBacking {
        void* map_base = nullptr;
        size_t map_len = 0;
        const uint8_t* data_ptr = nullptr;
        size_t data_len = 0;

        ~WPackedMmapBacking() noexcept {
#if defined(__linux__)
            if (map_base != nullptr && map_len > 0) {
                (void)::munmap(map_base, map_len);
            }
#endif
        }
    };
    std::shared_ptr<WPackedMmapBacking> w_packed_mmap_;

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

    // Unified read-only view over W_packed (prefers in-memory W_packed vector, falls back to POSIX mmap backing)
    std::span<const uint8_t> w_packed_span() const noexcept {
        if (!W_packed.empty()) {
            return {W_packed.data(), W_packed.size()};
        }
        if (w_packed_mmap_ && w_packed_mmap_->data_ptr != nullptr && w_packed_mmap_->data_len > 0) {
            return {w_packed_mmap_->data_ptr, w_packed_mmap_->data_len};
        }
        return {};
    }

    size_t w_packed_bytes() const noexcept {
        return w_packed_span().size();
    }

    bool w_packed_empty() const noexcept {
        return w_packed_span().empty();
    }

    void release_w_packed() noexcept {
        w_packed_mmap_.reset();
        std::vector<uint8_t>{}.swap(W_packed);
    }

    // Stream-loads `.azkp_model` directly into member vectors (or POSIX read-only mmap when use_mmap == true on Linux)
    static StaticModelBundle load_from_file(const std::string& path, bool use_mmap = false);

    // Validates all 44 tables, tokenizer digest match, and Phase-1 DAG/pivot/SSA invariants
    void validate(const TokenizerSpec& tok) const;

    // Fast structural/routing validation (checks all 44 sizes & 43 metadata tables, skips 24GB W int20 scan)
    void validate_metadata(const TokenizerSpec& tok) const;

    // A successful fused validation caches the canonical digest for this model.
    // Clear the flag before changing any model header or table contents.
    mutable bool has_canonical_static_digest = false;
    mutable Digest256 cached_canonical_static_digest{};

    // Worktree A (src/cpu/vm.cpp). Validate metadata, then check int20 bounds
    // while hashing each 2 MiB weight shard in one OpenMP or std::thread pass.
    // Validate weights by their global byte offsets even across shard boundaries.
    // Publish the digest in canonical shard order after validation succeeds.
    Digest256 validate_and_compute_static_digest(const TokenizerSpec& tok) const;

    // Worktree A (src/cpu/vm.cpp). Aliases the first byte of the retained weights
    // (w_packed_bytes() bytes at acquisition). The returned owner keeps that range
    // alive after release_w_packed(), for both vector and mmap backing. Empty
    // weights return an empty owner. Use the owner's pointer for retained spans.
    std::shared_ptr<const void> w_packed_lifetime_owner() const;

    int32_t w_at(uint32_t block_id, uint32_t r, uint32_t c) const noexcept {
        const size_t D = tier.D;
        const size_t idx = (static_cast<size_t>(block_id) * D * D + static_cast<size_t>(r) * D + c) * 3ULL;
        return unpack_i24_3bytes(w_packed_span().data() + idx);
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

#if defined(__linux__)
namespace detail {

// Thread-safe, zero-startup-cost coalescing 2 MiB THP arena pool for UninitVector<T>.
// Uses a MAP_NORESERVE virtual reservation (0 physical RSS until touched) so successive
// BatchWitness calls reuse already-faulted 2 MiB hugepages with 0 page faults, 0 fragmentation,
// and 0 extra Peak Host RSS (VmHWM). Strictly public-shape (100% G8-oblivious).
class HugepageExtentPool {
public:
    static constexpr size_t kHugePage = 2ULL << 20;            // 2 MiB
    static constexpr size_t kDefaultArena = 32ULL << 30;       // 32 GiB virtual (0 RSS until touched)
    static constexpr size_t kMaxRetainedBytes = 16ULL << 30;   // Trim idle physical pages above 16 GiB

    struct Extent {
        uintptr_t addr = 0;
        size_t size = 0;
        size_t slab_id = 0;
    };

    struct Slab {
        void* raw_base = nullptr;
        size_t raw_size = 0;
        uintptr_t usable_base = 0;
        size_t usable_size = 0;
        uintptr_t committed_end = 0;
    };

    static HugepageExtentPool& instance() {
        static HugepageExtentPool pool;
        return pool;
    }

    ~HugepageExtentPool() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : slabs_) {
            if (kv.second.raw_base != nullptr) {
                (void)::munmap(kv.second.raw_base, kv.second.raw_size);
            }
        }
        slabs_.clear();
        live_allocs_.clear();
        free_list_.clear();
    }

    void* alloc(size_t nbytes) {
        const size_t sz = (nbytes + kHugePage - 1ULL) & ~(kHugePage - 1ULL);
        {
            std::lock_guard<std::mutex> lk(mu_);
            // Lowest-address first-fit: always hands out the already-faulted low prefix first!
            size_t best_idx = free_list_.size();
            uintptr_t best_addr = std::numeric_limits<uintptr_t>::max();
            for (size_t i = 0; i < free_list_.size(); ++i) {
                if (free_list_[i].size >= sz && free_list_[i].addr < best_addr) {
                    best_addr = free_list_[i].addr;
                    best_idx = i;
                }
            }
            if (best_idx < free_list_.size()) {
                Extent ext = free_list_[best_idx];
                if (ext.size == sz) {
                    free_list_[best_idx] = free_list_.back();
                    free_list_.pop_back();
                } else {
                    free_list_[best_idx].addr += sz;
                    free_list_[best_idx].size -= sz;
                }
                live_allocs_[ext.addr] = ext.slab_id;
                return reinterpret_cast<void*>(ext.addr);
            }
        }

        // Reserve a new 2 MiB-aligned virtual THP arena (fallback to exact size if MAP_NORESERVE fails)
        size_t usable_sz = std::max<size_t>(sz, kDefaultArena);
        size_t raw_sz = usable_sz + kHugePage;
        void* raw = ::mmap(
            nullptr, raw_sz, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) {
            usable_sz = sz;
            raw_sz = usable_sz + kHugePage;
            raw = ::mmap(nullptr, raw_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED) {
                throw std::bad_alloc();
            }
        }
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t usable_base = (raw_addr + kHugePage - 1ULL) & ~(kHugePage - 1ULL);
#if defined(MADV_HUGEPAGE)
        (void)::madvise(reinterpret_cast<void*>(usable_base), usable_sz, MADV_HUGEPAGE);
#endif
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t sid = next_slab_id_++;
            slabs_[sid] = Slab{raw, raw_sz, usable_base, usable_sz, usable_base};
            live_allocs_[usable_base] = sid;
            if (usable_sz > sz) {
                free_list_.push_back(Extent{usable_base + sz, usable_sz - sz, sid});
            }
        }
        return reinterpret_cast<void*>(usable_base);
    }

    void dealloc(void* p, size_t nbytes) noexcept {
        if (p == nullptr) return;
        const size_t sz = (nbytes + kHugePage - 1ULL) & ~(kHugePage - 1ULL);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = live_allocs_.find(addr);
            if (it == live_allocs_.end()) {
                (void)::munmap(p, sz);
                return;
            }
            const size_t sid = it->second;
            live_allocs_.erase(it);

            auto sit = slabs_.find(sid);
            if (sit != slabs_.end()) {
                if (addr + sz > sit->second.committed_end) {
                    sit->second.committed_end = addr + sz;
                }
            }

            // Coalesce with any adjacent free extents in the same slab
            uintptr_t cur_addr = addr;
            size_t cur_sz = sz;
            bool merged = true;
            while (merged) {
                merged = false;
                for (size_t i = 0; i < free_list_.size(); ++i) {
                    if (free_list_[i].slab_id != sid) continue;
                    if (free_list_[i].addr + free_list_[i].size == cur_addr) {
                        cur_addr = free_list_[i].addr;
                        cur_sz += free_list_[i].size;
                        free_list_[i] = free_list_.back();
                        free_list_.pop_back();
                        merged = true;
                        break;
                    }
                    if (cur_addr + cur_sz == free_list_[i].addr) {
                        cur_sz += free_list_[i].size;
                        free_list_[i] = free_list_.back();
                        free_list_.pop_back();
                        merged = true;
                        break;
                    }
                }
            }
            free_list_.push_back(Extent{cur_addr, cur_sz, sid});

            // When all allocations are freed, retain up to kMaxRetainedBytes only in the primary slab (id 1)
            // and release all committed physical pages in secondary slabs via MADV_DONTNEED.
            // Execute MADV_DONTNEED while holding mu_ so no concurrent alloc() can reuse and write
            // into [keep_end, committed_end) before the kernel zeroes those pages (fixes MEDIUM #A1).
            if (live_allocs_.empty()) {
                for (auto& kv : slabs_) {
                    auto& slab = kv.second;
                    const uintptr_t keep_end =
                        (kv.first == 1ULL)
                            ? (slab.usable_base + std::min<size_t>(kMaxRetainedBytes, slab.usable_size))
                            : slab.usable_base;
                    if (slab.committed_end > keep_end) {
                        const uintptr_t trim_addr = keep_end;
                        const size_t trim_len = static_cast<size_t>(slab.committed_end - keep_end);
                        slab.committed_end = keep_end;
#if defined(MADV_DONTNEED)
                        (void)::madvise(reinterpret_cast<void*>(trim_addr), trim_len, MADV_DONTNEED);
#else
                        (void)trim_addr;
                        (void)trim_len;
#endif
                    }
                }
            }
        }
    }

    // Release physical pages of all currently free 2 MiB extents back to the OS immediately.
    void trim_free_extents() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& ext : free_list_) {
            auto sit = slabs_.find(ext.slab_id);
            if (sit == slabs_.end()) continue;
            auto& slab = sit->second;
            if (ext.addr >= slab.committed_end) continue;
            const uintptr_t trim_end = std::min(ext.addr + ext.size, slab.committed_end);
            if (trim_end > ext.addr) {
#if defined(MADV_DONTNEED)
                (void)::madvise(reinterpret_cast<void*>(ext.addr), static_cast<size_t>(trim_end - ext.addr), MADV_DONTNEED);
#endif
                if (trim_end == slab.committed_end) {
                    slab.committed_end = ext.addr;
                }
            }
        }
    }

    // Returns the unfaulted suffix [cold_ptr, cold_ptr + cold_bytes) of a live pooled allocation.
    std::pair<void*, size_t> cold_tail(void* p, size_t nbytes) noexcept {
        if (p == nullptr || nbytes < kHugePage) return {nullptr, 0};
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const uintptr_t end = addr + nbytes;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_allocs_.find(addr);
        if (it == live_allocs_.end()) return {p, nbytes};
        auto sit = slabs_.find(it->second);
        if (sit == slabs_.end()) return {p, nbytes};
        const uintptr_t c_end = sit->second.committed_end;
        if (end <= c_end) return {nullptr, 0};
        const uintptr_t start = (addr > c_end) ? addr : c_end;
        return {reinterpret_cast<void*>(start), static_cast<size_t>(end - start)};
    }

private:
    std::mutex mu_;
    size_t next_slab_id_ = 1;
    std::unordered_map<size_t, Slab> slabs_;
    std::unordered_map<uintptr_t, size_t> live_allocs_;
    std::vector<Extent> free_list_;
};

}  // namespace detail
#endif

// Standard C++20 default-initializing allocator for trivially default-constructible
// witness buffers: eliminates redundant single-threaded zero-fill in vector::resize()
// and backs >= 2 MiB buffers with the coalescing 2 MiB THP arena (64B posix_memalign
// for smaller buffers) for zero-fault warm reuse and aligned non-temporal stores.
template <typename T>
struct DefaultInitAllocator : std::allocator<T> {
    using value_type = T;
    template <typename U>
    struct rebind {
        using other = DefaultInitAllocator<U>;
    };

    DefaultInitAllocator() noexcept = default;
    template <typename U>
    DefaultInitAllocator(const DefaultInitAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const size_t nbytes = n * sizeof(T);
        if (nbytes == 0) {
            return nullptr;
        }
#if defined(__linux__)
        if (nbytes >= (2ULL << 20)) {
            return static_cast<T*>(detail::HugepageExtentPool::instance().alloc(nbytes));
        }
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, 64ULL, nbytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(ptr);
#else
        return static_cast<T*>(::operator new(nbytes));
#endif
    }

    void deallocate(T* p, size_t n) noexcept {
        if (p == nullptr) return;
#if defined(__linux__)
        const size_t nbytes = n * sizeof(T);
        if (nbytes >= (2ULL << 20)) {
            detail::HugepageExtentPool::instance().dealloc(p, nbytes);
        } else {
            std::free(p);
        }
#else
        (void)n;
        ::operator delete(p);
#endif
    }

    template <typename U>
    void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(ptr)) U;
    }

    template <typename U, typename... Args>
    void construct(U* ptr, Args&&... args) {
        ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
    }

    template <typename U>
    bool operator==(const DefaultInitAllocator<U>&) const noexcept {
        return true;
    }
    template <typename U>
    bool operator!=(const DefaultInitAllocator<U>&) const noexcept {
        return false;
    }
};

template <typename T>
using UninitVector = std::vector<T, DefaultInitAllocator<T>>;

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
    UninitVector<int32_t> X;       // (S_cap * T * D,)

    // Step 1: EmbedPool & Greedy
    std::vector<uint32_t> wid_emb;       // (B_emb_max * T,)
    UninitVector<int32_t> Y_emb;         // (B_emb_max * T * D,)
    UninitVector<int32_t> Z_logit;       // (T * V_pad,)
    std::vector<int32_t>  z_star;        // (T,)
    UninitVector<int64_t> delta_greedy;  // (T * V_pad,)

    // Step 2: LinearPool (populated when has_aux_tables == true)
    UninitVector<int64_t> Acc_lin;  // (N_lin * T * D,)
    UninitVector<int32_t> Q_lin;    // (N_lin * T * D,)
    UninitVector<int32_t> Res_lin;  // (N_lin * T * D,)
    UninitVector<int64_t> Z_lin;    // (N_lin * T * D,)
    UninitVector<int32_t> Y_lin;    // (N_lin * T * D,)

    // Step 3A: PointwisePool - RMSNorm
    UninitVector<int32_t> U_norm;      // (B_norm * T * D,)
    UninitVector<int32_t> U_eff;       // (B_norm * T * D,)
    std::vector<uint64_t> sigma_part;  // (B_norm * T,)
    std::vector<uint64_t> Sigma_grp;   // (G_norm * T,)
    std::vector<uint64_t> sigma_grp;   // (G_norm * T,)
    std::vector<uint64_t> h_half;      // (G_norm * T,)
    std::vector<uint64_t> b_odd;       // (G_norm * T,)
    std::vector<uint64_t> r_inv;       // (G_norm * T,)
    std::vector<uint64_t> rem_inv;     // (G_norm * T,)
    std::vector<uint64_t> r_slot;      // (B_norm * T,)
    UninitVector<int32_t> N_mid;       // (B_norm * T * D,)
    UninitVector<int32_t> Y_norm;      // (B_norm * T * D,)

    // Step 3B: PointwisePool - RoPE
    UninitVector<int32_t>  U_rope;   // (B_rope * T * D,)
    UninitVector<uint32_t> q_rot;    // (B_rope * T * (D/2),)
    UninitVector<uint32_t> phi_rot;  // (B_rope * T * (D/2),)
    UninitVector<uint32_t> lo_rot;   // (B_rope * T * (D/2),)
    UninitVector<int32_t>  c_raw;    // (B_rope * T * (D/2),)
    UninitVector<int32_t>  s_raw;    // (B_rope * T * (D/2),)
    UninitVector<int32_t>  c_rot;    // (B_rope * T * (D/2),)
    UninitVector<int32_t>  s_rot;    // (B_rope * T * (D/2),)
    UninitVector<int32_t>  Y_rope;   // (B_rope * T * D,)

    // Step 3C: PointwisePool - SwiGLU
    UninitVector<int32_t> U_gate;    // (B_swiglu * T * D,)
    UninitVector<int32_t> V_up;      // (B_swiglu * T * D,)
    UninitVector<int32_t> S_silu;    // (B_swiglu * T * D,)
    UninitVector<int32_t> Y_swiglu;  // (B_swiglu * T * D,)

    // Step 4: AttentionPool
    UninitVector<int32_t>  Q_attn;    // (B_attn * T * D,)
    UninitVector<int32_t>  K_attn;    // (B_attn * T * D,)
    UninitVector<int32_t>  V_attn;    // (B_attn * T * D,)
    UninitVector<int32_t>  Q_hat;     // (B_attn * T * D,)
    UninitVector<uint32_t> M_win;     // (B_attn * T * T,)
    UninitVector<uint32_t> b_out;     // (B_attn * T * T,)
    UninitVector<uint32_t> d_in;      // (B_attn * T * T,)
    UninitVector<uint32_t> d_out;     // (B_attn * T * T,)
    UninitVector<int64_t>  S_qk;      // (B_attn * T * T,)
    UninitVector<int64_t>  r_qk;      // (B_attn * T * T,)
    std::vector<int64_t>   m_max;     // (B_attn * T,)
    std::vector<uint32_t>  j_peak;    // (B_attn * T,)
    UninitVector<int64_t>  u_diff;    // (B_attn * T * T,)
    UninitVector<uint32_t> b_big;     // (B_attn * T * T,)
    UninitVector<uint32_t> u_idx;     // (B_attn * T * T,)
    UninitVector<int64_t>  d_big;     // (B_attn * T * T,)
    UninitVector<uint32_t> raw_exp;   // (B_attn * T * T,)
    UninitVector<uint32_t> m_keep;    // (B_attn * T * T,)
    UninitVector<uint32_t> E_attn;    // (B_attn * T * T,)
    std::vector<int64_t>   Z_attn;    // (B_attn * T,)
    UninitVector<int64_t>  Acc_attn;  // (B_attn * T * D,)
    std::vector<int32_t>   O_attn;    // (B_attn * T * D,)
    UninitVector<uint64_t> rem_attn;  // (B_attn * T * D,)

    // The minimal CUDA proving bus leaves Q_lin, Res_lin, Z_lin and Y_lin empty.
    bool derive_linear_from_acc_and_x = false;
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
        CudaLinearKernelMode mode = CudaLinearKernelMode::PTX_IMMA_3X3,
        bool return_checked_logits = true);

    // Constant-shape branchless full-container CUDA batch witness execution
    BatchWitnessBus run_batch_witness(
        const std::vector<uint32_t>& prompt,
        const std::vector<uint32_t>& response,
        uint32_t max_new_tokens,
        CudaLinearKernelMode mode = CudaLinearKernelMode::DENSE_SCALAR,
        bool materialize_aux_tables = true,
        bool minimal_online_bus = false);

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
