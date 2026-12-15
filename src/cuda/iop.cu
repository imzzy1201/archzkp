#include "archzkp/iop/iop.hpp"
#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace archzkp::cuda {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255ULL);
}

inline uint32_t host_ctz_u64(uint64_t x) noexcept {
    if (x == 0ULL) return 64U;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0U;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1U;
        ++n;
    }
    return n;
#endif
}

inline uint32_t host_popcount_u64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    uint32_t n = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++n;
    }
    return n;
#endif
}

inline uint64_t host_compact_bits_u64(uint64_t x, uint64_t mask) noexcept {
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    uint64_t m = mask;
    while (m != 0ULL) {
        const uint32_t b = host_ctz_u64(m);
        res |= ((x >> b) & 1ULL) << out_bit;
        ++out_bit;
        m &= (m - 1ULL);
    }
    return res;
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) { alloc(count, what); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) {
        o.ptr = nullptr;
        o.cap = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            cap = o.cap;
            o.ptr = nullptr;
            o.cap = 0;
        }
        return *this;
    }
    ~DeviceBuf() { reset(); }

    void alloc(size_t count, const char* what) {
        reset();
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
            cap = count;
        }
    }
    void ensure(size_t count, const char* what) {
        if (count > cap) {
            alloc(count, what);
        }
    }
    void adopt(T* p, size_t c) noexcept {
        reset();
        ptr = p;
        cap = c;
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
    T* get() const noexcept { return ptr; }
    size_t capacity() const noexcept { return cap; }
};

// ============================================================================
// Persistent IOP GPU Context: Pinned Staging, Zero-Copy Cache, Reusable Arena
// ============================================================================

struct CachedRange {
    uintptr_t host_begin = 0;
    uintptr_t host_end = 0;
    uintptr_t dev_base = 0;
    size_t elem_size = 0;
};

struct CompactCachedRange {
    uintptr_t host_begin = 0;
    uintptr_t host_end = 0;
    uintptr_t dev_base = 0;
    uint8_t compact_mode = 0U;  // 1=u8, 2=u8_4k (val << 12), 3=u16
    uint64_t owner_id = 0ULL;
};

struct IopGpuContext {
    static constexpr size_t kStageBytes = 32ULL << 20;           // 32 MiB x 2 pinned staging = 64 MiB
    static constexpr size_t kMaxRetainedArenaBytes = 20ULL << 30;  // Keep up to 20 GiB across IOP calls (freed pre-PCS)
    static constexpr size_t kArenaGranularity = 64ULL << 20;
    static constexpr unsigned kMaxReduceBlocks = 1056U;          // 8 * 132 SMs on Hopper H200

    bool initialized = false;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
    uint8_t* h_stage[2] = {nullptr, nullptr};
    bool stage_pending[2] = {false, false};
    cudaStream_t stage_stream[2] = {nullptr, nullptr};
    uint32_t next_stage_slot = 0U;
    ExtField* h_scalar_out = nullptr;  // Pinned 16-ExtField readback buffer (384 B)
    uint32_t* h_pole_out = nullptr;    // Pinned 4 B pole/oob flag readback

    // Main reusable HBM3e slab arena shared by CudaZeroCheckSession & CudaLogUpGkrTree
    uint8_t* d_arena = nullptr;
    size_t arena_cap = 0;
    bool arena_in_use = false;

    // Small persistent auxiliary device workspace (reused across ZeroCheck, LogUp-GKR & Jagged rounds)
    ExtField* d_eq_lo = nullptr;
    size_t cap_eq_lo = 0;
    ExtField* d_eq_hi = nullptr;
    size_t cap_eq_hi = 0;
    ExtField* d_bout = nullptr;
    size_t cap_bout = 0;
    ExtField* d_out4 = nullptr;
    ExtField* d_acc3 = nullptr;
    ExtField* d_acc4 = nullptr;
    ExtField* d_tau = nullptr;
    size_t cap_tau = 0;
    ExtField* d_fold_w = nullptr;  // Multi-round eq weights for streamed folding
    uint32_t* d_pole = nullptr;
    bool aux_in_use = false;
    static constexpr size_t kCompactPadElems = 1ULL << 20;
    DeviceBuf<Fp> compact_pad[2];

    // Active zero-copy HBM3e host->device cached ranges (from ScopedGpuTreeDataCache / ScopedGpuFpSpanCache)
    std::vector<CachedRange> cached_ranges;
    // Active compact u8/u8_4k/u16 HBM3 cached ranges (from ScopedGpuCompactFpCache)
    std::vector<CompactCachedRange> compact_ranges;
    uint64_t next_compact_owner_id = 1ULL;

    void ensure_init() {
        if (initialized) return;
        cuda_ensure_vram_envelope();
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "iop create stream");
        check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "iop create copy_stream");
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_stage[i], cudaEventDisableTiming), "iop create stage event");
            check_cuda(cudaEventCreateWithFlags(&ev_h2d_done[i], cudaEventDisableTiming), "iop create h2d event");
            check_cuda(cudaEventCreateWithFlags(&ev_comp_done[i], cudaEventDisableTiming), "iop create comp event");
        }
        check_cuda(cudaMallocHost(&h_scalar_out, 16ULL * sizeof(ExtField)), "iop mallocHost h_scalar_out");
        check_cuda(cudaMallocHost(&h_pole_out, sizeof(uint32_t)), "iop mallocHost h_pole_out");
        check_cuda(cudaMalloc(&d_out4, 4ULL * sizeof(ExtField)), "iop malloc d_out4");
        check_cuda(cudaMalloc(&d_acc3, 3ULL * sizeof(ExtField)), "iop malloc d_acc3");
        check_cuda(cudaMalloc(&d_acc4, 4ULL * sizeof(ExtField)), "iop malloc d_acc4");
        check_cuda(cudaMalloc(&d_pole, sizeof(uint32_t)), "iop malloc d_pole");
        cap_bout = 4ULL * kMaxReduceBlocks;
        check_cuda(cudaMalloc(&d_bout, cap_bout * sizeof(ExtField)), "iop malloc d_bout");
        cap_tau = 64ULL;
        check_cuda(cudaMalloc(&d_tau, cap_tau * sizeof(ExtField)), "iop malloc d_tau");
        check_cuda(cudaMalloc(&d_fold_w, (1ULL << CudaJaggedReductionSession::kMaxStreamRounds) * sizeof(ExtField)),
                   "iop malloc d_fold_w");
        initialized = true;
    }

    void ensure_staging() {
        ensure_init();
        if (h_stage[0] == nullptr) {
            check_cuda(cudaMallocHost(&h_stage[0], kStageBytes), "iop mallocHost stage0");
            check_cuda(cudaMallocHost(&h_stage[1], kStageBytes), "iop mallocHost stage1");
        }
    }

    void ensure_eq_bufs(size_t n_lo, size_t n_hi) {
        ensure_init();
        if (n_lo > cap_eq_lo) {
            if (d_eq_lo != nullptr) (void)cudaFree(d_eq_lo);
            const size_t alloc_n = std::max<size_t>(n_lo, 1ULL << 16);
            check_cuda(cudaMalloc(&d_eq_lo, alloc_n * sizeof(ExtField)), "iop malloc d_eq_lo");
            cap_eq_lo = alloc_n;
        }
        if (n_hi > cap_eq_hi) {
            if (d_eq_hi != nullptr) (void)cudaFree(d_eq_hi);
            const size_t alloc_n = std::max<size_t>(n_hi, 1ULL << 16);
            check_cuda(cudaMalloc(&d_eq_hi, alloc_n * sizeof(ExtField)), "iop malloc d_eq_hi");
            cap_eq_hi = alloc_n;
        }
    }

    void ensure_tau_cap(size_t n) {
        ensure_init();
        if (n > cap_tau) {
            if (d_tau != nullptr) (void)cudaFree(d_tau);
            const size_t alloc_n = std::max<size_t>(n, 64ULL);
            check_cuda(cudaMalloc(&d_tau, alloc_n * sizeof(ExtField)), "iop malloc d_tau");
            cap_tau = alloc_n;
        }
    }

    void clear_stage_pending_for_stream(cudaStream_t synced_stream) noexcept {
        for (int s = 0; s < 2; ++s) {
            if (stage_pending[s] && stage_stream[s] == synced_stream) {
                stage_pending[s] = false;
                stage_stream[s] = nullptr;
            }
        }
    }

    // Fast double-buffered pinned H2D upload on a target stream using OpenMP host memcpy + overlapped DMA!
    // Copies out of `src_host` into pinned staging before returning, so caller may free `src_host` immediately.
    void upload_host_to_dev_on_stream(void* dst_dev,
                                      const void* src_host,
                                      size_t bytes,
                                      cudaStream_t target_stream,
                                      bool sync_after = true) {
        if (bytes == 0) return;
        ensure_staging();
        const auto* src_b = static_cast<const uint8_t*>(src_host);
        auto* dst_b = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < bytes; off += kStageBytes) {
            const size_t take = std::min(kStageBytes, bytes - off);
            const uint32_t slot = next_stage_slot;
            next_stage_slot ^= 1U;
            if (stage_pending[slot]) {
                check_cuda(cudaEventSynchronize(ev_stage[slot]), "iop upload stage sync");
                stage_pending[slot] = false;
                stage_stream[slot] = nullptr;
            }
            if (take >= (1ULL << 20)) {
                parallel_host_memcpy_omp(h_stage[slot], src_b + off, take);
            } else {
                std::memcpy(h_stage[slot], src_b + off, take);
            }
            check_cuda(cudaMemcpyAsync(dst_b + off, h_stage[slot], take, cudaMemcpyHostToDevice, target_stream),
                       "iop upload stage h2d");
            check_cuda(cudaEventRecord(ev_stage[slot], target_stream), "iop upload stage event");
            stage_stream[slot] = target_stream;
            stage_pending[slot] = true;
        }
        if (sync_after) {
            check_cuda(cudaStreamSynchronize(target_stream), "iop upload sync");
            clear_stage_pending_for_stream(target_stream);
        }
    }

    void upload_host_to_dev(void* dst_dev, const void* src_host, size_t bytes, bool sync_after = true) {
        upload_host_to_dev_on_stream(dst_dev, src_host, bytes, stream, sync_after);
    }

    // Build LSB-first eq(gammas) on the host and upload it into d_fold_w.
    void upload_eq_weights_host(std::span<const ExtField> gammas) {
        constexpr auto max_rounds = CudaJaggedReductionSession::kMaxStreamRounds;
        ARCHZKP_CHECK(!gammas.empty() && gammas.size() <= max_rounds);
        std::array<ExtField, 1U << max_rounds> h_w;
        h_w[0] = ExtField::one();
        size_t len = 1;
        const ExtField one = ExtField::one();
        for (const ExtField& g : gammas) {
            const ExtField om = one - g;
            for (size_t i = len; i > 0; --i) {
                const ExtField v = h_w[i - 1];
                h_w[i - 1] = v * om;
                h_w[len + (i - 1)] = v * g;
            }
            len <<= 1;
        }
        upload_host_to_dev(d_fold_w, h_w.data(), len * sizeof(ExtField), false);
    }

    uint8_t* acquire_arena(size_t need_bytes, DeviceBuf<uint8_t>& owned_fallback, bool& borrowed_out) {
        ensure_init();
        borrowed_out = false;
        if (need_bytes == 0) return nullptr;
        const size_t aligned_need = align_up_256(need_bytes);
        if (!arena_in_use) {
            if (aligned_need > arena_cap) {
                if (d_arena != nullptr) {
                    if (copy_stream != nullptr) {
                        check_cuda(cudaStreamSynchronize(copy_stream), "iop arena grow copy sync");
                        clear_stage_pending_for_stream(copy_stream);
                    }
                    if (stream != nullptr) {
                        check_cuda(cudaStreamSynchronize(stream), "iop arena grow sync");
                        clear_stage_pending_for_stream(stream);
                    }
                    (void)cudaFree(d_arena);
                    d_arena = nullptr;
                    arena_cap = 0;
                }
                const size_t gran = kArenaGranularity;
                size_t alloc_bytes = ((aligned_need + gran - 1ULL) / gran) * gran;
                if (alloc_bytes < aligned_need) alloc_bytes = aligned_need;
                cudaError_t err = cudaMalloc(&d_arena, alloc_bytes);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    alloc_bytes = aligned_need;
                    check_cuda(cudaMalloc(&d_arena, alloc_bytes), "iop malloc d_arena");
                }
                arena_cap = alloc_bytes;
            }
            arena_in_use = true;
            borrowed_out = true;
            return d_arena;
        }
        owned_fallback.alloc(aligned_need, "iop malloc fallback arena");
        return owned_fallback.get();
    }

    void release_arena(bool borrowed) noexcept {
        if (!borrowed) return;
        arena_in_use = false;
        if (d_arena != nullptr && arena_cap > kMaxRetainedArenaBytes) {
            if (copy_stream != nullptr) {
                (void)cudaStreamSynchronize(copy_stream);
                clear_stage_pending_for_stream(copy_stream);
            }
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
                clear_stage_pending_for_stream(stream);
            }
            (void)cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
    }

    template <typename T>
    const T* lookup_cached_dev_ptr(const T* host_ptr, size_t count) const noexcept {
        if (host_ptr == nullptr || count == 0 || cached_ranges.empty()) return nullptr;
        const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_ptr);
        const uintptr_t bytes = count * sizeof(T);
        if (h_beg > UINTPTR_MAX - bytes) return nullptr;
        const uintptr_t h_end = h_beg + bytes;
        for (const auto& r : cached_ranges) {
            if (h_beg >= r.host_begin && h_end <= r.host_end) {
                const uintptr_t off = h_beg - r.host_begin;
                if ((off % alignof(T)) == 0U) {
                    return reinterpret_cast<const T*>(r.dev_base + off);
                }
            }
        }
        return nullptr;
    }

    bool lookup_compact_dev_ptr(const Fp* host_ptr,
                                size_t count,
                                const void*& dev_ptr_out,
                                uint8_t& compact_mode_out) const noexcept {
        dev_ptr_out = nullptr;
        compact_mode_out = 0U;
        if (host_ptr == nullptr || count == 0ULL || compact_ranges.empty()) return false;
        const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_ptr);
        const uintptr_t bytes = count * sizeof(Fp);
        if (h_beg > UINTPTR_MAX - bytes) return false;
        const uintptr_t h_end = h_beg + bytes;
        for (const auto& r : compact_ranges) {
            if (h_beg >= r.host_begin && h_end <= r.host_end) {
                const uintptr_t byte_off = h_beg - r.host_begin;
                if ((byte_off % sizeof(Fp)) == 0U) {
                    const size_t elem_off = static_cast<size_t>(byte_off / sizeof(Fp));
                    const size_t elem_stride = (r.compact_mode == 3U) ? 2ULL : 1ULL;
                    dev_ptr_out = reinterpret_cast<const void*>(r.dev_base + elem_off * elem_stride);
                    compact_mode_out = r.compact_mode;
                    return true;
                }
            }
        }
        return false;
    }

    // O(1) strided probe across 2048 points (+ last elem) to pick optimal compact candidate widths.
    // Supports u8 (mode 1: v <= 255), u8_4k (mode 2: v == k*4096, k <= 255), and u16 (mode 3: v <= 65535).
    static bool probe_compact_candidates(std::span<const Fp> host_fp,
                                         std::array<uint8_t, 3>& candidates_out,
                                         uint32_t& num_cand_out) noexcept {
        num_cand_out = 0U;
        const size_t n = host_fp.size();
        if (n == 0ULL) return false;

        bool all_u8 = true;
        bool all_u8_4k = true;
        bool all_u16 = true;
        const size_t step = std::max<size_t>(1ULL, n / 2048ULL);
        auto check_sample = [&](uint64_t v) noexcept {
            if (v > 255ULL) all_u8 = false;
            if ((v & ~0xFF000ULL) != 0ULL) all_u8_4k = false;
            if (v > 65535ULL) all_u16 = false;
        };
        for (size_t i = 0ULL; i < n; i += step) {
            check_sample(host_fp[i].v);
            if (!all_u16 && !all_u8_4k) break;
        }
        if (all_u16 || all_u8_4k) {
            check_sample(host_fp[n - 1ULL].v);
        }
        if (!all_u16 && !all_u8_4k) return false;

        if (all_u8) candidates_out[num_cand_out++] = 1U;
        if (all_u8_4k) candidates_out[num_cand_out++] = 2U;
        if (all_u16) candidates_out[num_cand_out++] = 3U;
        return num_cand_out > 0U;
    }

    // 1-pass streaming OpenMP downcast + double-buffered pinned H2D into compact u8 / u8_4k / u16 HBM3 buffer.
    // Verifies EVERY element in-flight; on any overflow or VRAM shortage frees cleanly and returns false.
    bool try_compact_upload_fp(std::span<const Fp> host_fp,
                               uint64_t min_headroom_bytes,
                               void*& dev_out,
                               uint8_t& mode_out) {
        dev_out = nullptr;
        mode_out = 0U;
        const size_t n = host_fp.size();
        if (n == 0ULL) return false;

        std::array<uint8_t, 3> candidates{};
        uint32_t num_cand = 0U;
        if (!probe_compact_candidates(host_fp, candidates, num_cand)) return false;

        ensure_staging();

        for (uint32_t ci = 0U; ci < num_cand; ++ci) {
            const uint8_t mode = candidates[ci];
            const size_t elem_b = (mode == 3U) ? 2ULL : 1ULL;
            const size_t alloc_b = n * elem_b;

            uint64_t free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
            if (free_b < static_cast<uint64_t>(alloc_b) + min_headroom_bytes) {
                if (!arena_in_use && d_arena != nullptr &&
                    cuda_iop_effective_free_vram_bytes() >= static_cast<uint64_t>(alloc_b) + min_headroom_bytes) {
                    release_device_scratch();
                    free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
                }
                if (free_b < static_cast<uint64_t>(alloc_b) + min_headroom_bytes) {
                    continue;
                }
            }

            void* d_ptr = nullptr;
            if (cudaMalloc(&d_ptr, alloc_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }

            auto* dst_b = static_cast<uint8_t*>(d_ptr);
            const size_t chunk_elems = kStageBytes / elem_b;
            bool ok = true;
            try {
                for (size_t off = 0ULL; off < n; off += chunk_elems) {
                    const size_t take = std::min(chunk_elems, n - off);
                    const uint32_t slot = next_stage_slot;
                    next_stage_slot ^= 1U;
                    if (stage_pending[slot]) {
                        check_cuda(cudaEventSynchronize(ev_stage[slot]), "iop compact stage sync");
                        stage_pending[slot] = false;
                        stage_stream[slot] = nullptr;
                    }
                    if (mode == 1U) {
                        ok = parallel_pack_fp_to_u8_omp(h_stage[slot], host_fp.data() + off, take);
                    } else if (mode == 2U) {
                        ok = parallel_pack_fp_to_u8_4k_omp(h_stage[slot], host_fp.data() + off, take);
                    } else {
                        ok = parallel_pack_fp_to_u16_omp(
                            reinterpret_cast<uint16_t*>(h_stage[slot]), host_fp.data() + off, take);
                    }
                    if (!ok) {
                        break;
                    }
                    check_cuda(cudaMemcpyAsync(dst_b + off * elem_b, h_stage[slot], take * elem_b,
                                               cudaMemcpyHostToDevice, stream),
                               "iop compact h2d");
                    check_cuda(cudaEventRecord(ev_stage[slot], stream), "iop compact stage event");
                    stage_stream[slot] = stream;
                    stage_pending[slot] = true;
                }
                check_cuda(cudaStreamSynchronize(stream), "iop compact finish sync");
                clear_stage_pending_for_stream(stream);
            } catch (...) {
                (void)cudaStreamSynchronize(stream);
                clear_stage_pending_for_stream(stream);
                (void)cudaFree(d_ptr);
                return false;
            }

            if (ok) {
                dev_out = d_ptr;
                mode_out = mode;
                return true;
            }
            (void)cudaFree(d_ptr);
        }
        return false;
    }

    // Reclaim idle GPU VRAM scratch (d_arena / d_eq_lo / d_eq_hi) WITHOUT churning pinned host staging!
    void release_device_scratch() noexcept {
        if (!initialized) return;
        if (copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
            clear_stage_pending_for_stream(copy_stream);
        }
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            clear_stage_pending_for_stream(stream);
        }
        if (!arena_in_use && d_arena != nullptr) {
            (void)cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
        for (auto& pad : compact_pad) pad.reset();
        if (!aux_in_use) {
            if (d_eq_lo != nullptr) {
                (void)cudaFree(d_eq_lo);
                d_eq_lo = nullptr;
                cap_eq_lo = 0;
            }
            if (d_eq_hi != nullptr) {
                (void)cudaFree(d_eq_hi);
                d_eq_hi = nullptr;
                cap_eq_hi = 0;
            }
        }
    }

    size_t idle_device_scratch_bytes() const noexcept {
        const size_t arena = arena_in_use ? 0 : arena_cap;
        const size_t eq = aux_in_use ? 0 : (cap_eq_lo + cap_eq_hi) * sizeof(ExtField);
        return arena + eq + (compact_pad[0].capacity() + compact_pad[1].capacity()) * sizeof(Fp);
    }

    void release_scratch() noexcept {
        if (!initialized) return;
        release_device_scratch();
        stage_pending[0] = false;
        stage_pending[1] = false;
        stage_stream[0] = nullptr;
        stage_stream[1] = nullptr;
        if (h_stage[0] != nullptr) {
            (void)cudaFreeHost(h_stage[0]);
            h_stage[0] = nullptr;
        }
        if (h_stage[1] != nullptr) {
            (void)cudaFreeHost(h_stage[1]);
            h_stage[1] = nullptr;
        }
    }
};

struct DualStreamGuard {
    IopGpuContext& ctx;
    bool active = true;
    ~DualStreamGuard() {
        if (active && ctx.initialized) {
            if (ctx.copy_stream != nullptr) {
                (void)cudaStreamSynchronize(ctx.copy_stream);
                ctx.clear_stage_pending_for_stream(ctx.copy_stream);
            }
            if (ctx.stream != nullptr) {
                (void)cudaStreamSynchronize(ctx.stream);
                ctx.clear_stage_pending_for_stream(ctx.stream);
            }
        }
    }
};

// Intentionally leaked singleton pointer: avoids CUDA driver calls during static exit destruction.
IopGpuContext& iop_ctx() {
    static IopGpuContext* g_ctx = new IopGpuContext();
    return *g_ctx;
}

// ============================================================================
// Device Helpers: Warp Reduction, Shared Mem, Bit-Run Extraction (0 B Spills)
// ============================================================================

__device__ __forceinline__ ExtField dev_warp_reduce_ext(ExtField v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t r0 = __shfl_down_sync(0xFFFFFFFFU, v.c0.v, offset);
        const uint64_t r1 = __shfl_down_sync(0xFFFFFFFFU, v.c1.v, offset);
        const uint64_t r2 = __shfl_down_sync(0xFFFFFFFFU, v.c2.v, offset);
        v.c0 += Fp::from_raw_unchecked(r0);
        v.c1 += Fp::from_raw_unchecked(r1);
        v.c2 += Fp::from_raw_unchecked(r2);
    }
    return v;
}

__device__ __forceinline__ void dev_store_smem_ext(uint64_t* base, unsigned slot, const ExtField& e) {
    base[3U * slot + 0U] = e.c0.v;
    base[3U * slot + 1U] = e.c1.v;
    base[3U * slot + 2U] = e.c2.v;
}

__device__ __forceinline__ ExtField dev_load_smem_ext(const uint64_t* base, unsigned slot) {
    return ExtField(Fp::from_raw_unchecked(base[3U * slot + 0U]),
                    Fp::from_raw_unchecked(base[3U * slot + 1U]),
                    Fp::from_raw_unchecked(base[3U * slot + 2U]));
}

// Encodes up to 4 contiguous bit runs in scalar fields (zero indexed local arrays!).
struct BitRunDesc {
    uint64_t full_mask = 0ULL;
    uint64_t run_mask0 = 0ULL;
    uint64_t run_mask1 = 0ULL;
    uint64_t run_mask2 = 0ULL;
    uint64_t run_mask3 = 0ULL;
    uint8_t n_runs = 0U;  // 0=const, 1..4=runs, 255=identity, 254=generic __ffsll fallback
    uint8_t src_shift0 = 0U;
    uint8_t src_shift1 = 0U;
    uint8_t src_shift2 = 0U;
    uint8_t src_shift3 = 0U;
    uint8_t dst_shift0 = 0U;
    uint8_t dst_shift1 = 0U;
    uint8_t dst_shift2 = 0U;
    uint8_t dst_shift3 = 0U;
};

inline BitRunDesc make_bit_run_desc(uint64_t mask, uint32_t dom_bits) noexcept {
    BitRunDesc d{};
    d.full_mask = mask;
    if (mask == 0ULL) {
        d.n_runs = 0U;
        return d;
    }
    const uint64_t full_dom_mask = (dom_bits >= 64U) ? ~0ULL : ((1ULL << dom_bits) - 1ULL);
    if (mask == full_dom_mask) {
        d.n_runs = 255U;
        return d;
    }

    uint64_t rem = mask;
    uint32_t dst = 0U;
    uint32_t count = 0U;
    while (rem != 0ULL) {
        const uint32_t src = host_ctz_u64(rem);
        const uint64_t shifted = rem >> src;
        const uint64_t inv = ~shifted;
        const uint32_t width = (inv == 0ULL) ? (64U - src) : host_ctz_u64(inv);
        const uint64_t rmask = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        if (count == 0U) {
            d.src_shift0 = static_cast<uint8_t>(src);
            d.dst_shift0 = static_cast<uint8_t>(dst);
            d.run_mask0 = rmask;
        } else if (count == 1U) {
            d.src_shift1 = static_cast<uint8_t>(src);
            d.dst_shift1 = static_cast<uint8_t>(dst);
            d.run_mask1 = rmask;
        } else if (count == 2U) {
            d.src_shift2 = static_cast<uint8_t>(src);
            d.dst_shift2 = static_cast<uint8_t>(dst);
            d.run_mask2 = rmask;
        } else if (count == 3U) {
            d.src_shift3 = static_cast<uint8_t>(src);
            d.dst_shift3 = static_cast<uint8_t>(dst);
            d.run_mask3 = rmask;
        } else {
            d.n_runs = 254U;
            return d;
        }
        ++count;
        dst += width;
        const uint64_t clear_bits = (width >= 64U) ? ~0ULL : (rmask << src);
        rem &= ~clear_bits;
    }
    d.n_runs = static_cast<uint8_t>(count);
    return d;
}

__device__ __forceinline__ uint64_t dev_compact_bits_fast(uint64_t x, const BitRunDesc& d) {
    if (d.n_runs == 255U) return x;
    if (d.n_runs == 0U) return 0ULL;
    if (d.n_runs == 1U) {
        return (x >> d.src_shift0) & d.run_mask0;
    }
    if (d.n_runs == 2U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1);
    }
    if (d.n_runs == 3U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2);
    }
    if (d.n_runs == 4U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2) |
               (((x >> d.src_shift3) & d.run_mask3) << d.dst_shift3);
    }
    uint64_t m = d.full_mask;
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    while (m != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
        res |= ((x >> bit) & 1ULL) << out_bit;
        ++out_bit;
        m &= (m - 1ULL);
    }
    return res;
}

// ============================================================================
// GPU Split-Eq / Kronecker-Eq & Single-Block Final Reduction Kernels
// ============================================================================

// Generates BOTH eq_lo (blockIdx.y == 0) and eq_hi (blockIdx.y == 1) in a single launch!
// Supports m_lo, m_hi <= 18 (covers all Gruen split-eq tables up to ell = 37).
__global__ __launch_bounds__(256) void build_split_eq_pair_kernel(const ExtField* __restrict__ pt,
                                                                  uint32_t m_lo,
                                                                  uint32_t m_hi,
                                                                  ExtField* __restrict__ eq_lo,
                                                                  ExtField* __restrict__ eq_hi) {
    __shared__ uint64_t s_pt[18 * 3];
    __shared__ uint64_t s_a[512 * 3];
    __shared__ uint64_t s_b[512 * 3];

    const unsigned tid = threadIdx.x;
    const bool is_hi = (blockIdx.y != 0U);
    const uint32_t m = is_hi ? m_hi : m_lo;
    const ExtField* src_pt = is_hi ? (pt + m_lo) : pt;
    ExtField* out = is_hi ? eq_hi : eq_lo;

    if (m == 0U) {
        if (blockIdx.x == 0U && tid == 0U) {
            out[0] = ExtField::one();
        }
        return;
    }

    if (tid < m) {
        dev_store_smem_ext(s_pt, tid, src_pt[tid]);
    }
    __syncthreads();

    const uint32_t m0 = m >> 1U;
    const uint32_t m1 = m - m0;
    const unsigned n0 = 1U << m0;
    const unsigned n1 = 1U << m1;
    const ExtField one = ExtField::one();

    for (unsigned i0 = tid; i0 < n0; i0 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((i0 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, i0, acc);
    }
    for (unsigned i1 = tid; i1 < n1; i1 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((i1 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, i1, acc);
    }
    __syncthreads();

    const size_t n_total = size_t(1) << m;
    const size_t lo_mask = static_cast<size_t>(n0 - 1U);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = dev_load_smem_ext(s_a, static_cast<unsigned>(idx & lo_mask)) *
                   dev_load_smem_ext(s_b, static_cast<unsigned>(idx >> m0));
    }
}

__global__ __launch_bounds__(256) void build_eq_table_small_kernel(const ExtField* __restrict__ pt,
                                                                   uint32_t m,
                                                                   ExtField* __restrict__ out) {
    __shared__ uint64_t s_pt[18 * 3];
    __shared__ uint64_t s_a[512 * 3];
    __shared__ uint64_t s_b[512 * 3];

    const unsigned tid = threadIdx.x;
    if (m == 0U) {
        if (blockIdx.x == 0U && tid == 0U) {
            out[0] = ExtField::one();
        }
        return;
    }

    if (tid < m) {
        dev_store_smem_ext(s_pt, tid, pt[tid]);
    }
    __syncthreads();

    const uint32_t m0 = m >> 1U;
    const uint32_t m1 = m - m0;
    const unsigned n0 = 1U << m0;
    const unsigned n1 = 1U << m1;
    const ExtField one = ExtField::one();

    for (unsigned i0 = tid; i0 < n0; i0 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m0; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, b);
            acc *= (((i0 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_a, i0, acc);
    }
    for (unsigned i1 = tid; i1 < n1; i1 += 256U) {
        ExtField acc = one;
        for (uint32_t b = 0U; b < m1; ++b) {
            const ExtField p = dev_load_smem_ext(s_pt, m0 + b);
            acc *= (((i1 >> b) & 1U) != 0U) ? p : (one - p);
        }
        dev_store_smem_ext(s_b, i1, acc);
    }
    __syncthreads();

    const size_t n_total = size_t(1) << m;
    const size_t lo_mask = static_cast<size_t>(n0 - 1U);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = dev_load_smem_ext(s_a, static_cast<unsigned>(idx & lo_mask)) *
                   dev_load_smem_ext(s_b, static_cast<unsigned>(idx >> m0));
    }
}

__global__ void kronecker_mul_ext_kernel(const ExtField* __restrict__ eq_lo,
                                         const ExtField* __restrict__ eq_hi,
                                         uint32_t m_lo,
                                         size_t n_total,
                                         ExtField* __restrict__ out) {
    const size_t lo_mask = (size_t(1) << m_lo) - 1ULL;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < n_total; idx += stride) {
        out[idx] = eq_lo[idx & lo_mask] * eq_hi[idx >> m_lo];
    }
}

template <int K>
__global__ __launch_bounds__(256) void reduce_block_sums_ext_k_kernel(const ExtField* __restrict__ block_in,
                                                                      unsigned num_blocks,
                                                                      ExtField* __restrict__ out_k) {
    __shared__ uint64_t s_red[4][8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    ExtField a3 = ExtField::zero();

    for (unsigned b = tid; b < num_blocks; b += 256U) {
        a0 += block_in[K * b + 0U];
        if constexpr (K >= 2) a1 += block_in[K * b + 1U];
        if constexpr (K >= 3) a2 += block_in[K * b + 2U];
        if constexpr (K >= 4) a3 += block_in[K * b + 3U];
    }

    a0 = dev_warp_reduce_ext(a0);
    if constexpr (K >= 2) a1 = dev_warp_reduce_ext(a1);
    if constexpr (K >= 3) a2 = dev_warp_reduce_ext(a2);
    if constexpr (K >= 4) a3 = dev_warp_reduce_ext(a3);

    if (lane == 0U) {
        dev_store_smem_ext(s_red[0], warp, a0);
        if constexpr (K >= 2) dev_store_smem_ext(s_red[1], warp, a1);
        if constexpr (K >= 3) dev_store_smem_ext(s_red[2], warp, a2);
        if constexpr (K >= 4) dev_store_smem_ext(s_red[3], warp, a3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_red[0], lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        if (lane == 0U) out_k[0] = b0;
        if constexpr (K >= 2) {
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_red[1], lane) : ExtField::zero();
            b1 = dev_warp_reduce_ext(b1);
            if (lane == 0U) out_k[1] = b1;
        }
        if constexpr (K >= 3) {
            ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_red[2], lane) : ExtField::zero();
            b2 = dev_warp_reduce_ext(b2);
            if (lane == 0U) out_k[2] = b2;
        }
        if constexpr (K >= 4) {
            ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_red[3], lane) : ExtField::zero();
            b3 = dev_warp_reduce_ext(b3);
            if (lane == 0U) out_k[3] = b3;
        }
    }
}

void launch_build_split_eq_pair(const ExtField* d_pt,
                                uint32_t m_lo,
                                uint32_t m_hi,
                                ExtField* d_eq_lo,
                                ExtField* d_eq_hi,
                                cudaStream_t stream) {
    ARCHZKP_CHECK(m_lo <= 18U && m_hi <= 18U);
    const size_t max_n = size_t(1) << std::max(m_lo, m_hi);
    const unsigned blocks_x = static_cast<unsigned>(std::min<size_t>((max_n + 255ULL) / 256ULL, 512ULL));
    build_split_eq_pair_kernel<<<dim3(blocks_x, 2U), 256, 0, stream>>>(d_pt, m_lo, m_hi, d_eq_lo, d_eq_hi);
    check_cuda(cudaGetLastError(), "build_split_eq_pair_kernel");
}

void launch_build_eq_table_gpu(const ExtField* d_pt,
                               uint32_t m,
                               ExtField* d_out,
                               IopGpuContext& ctx) {
    if (m <= 18U) {
        const size_t n = size_t(1) << m;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + 255ULL) / 256ULL, 512ULL));
        build_eq_table_small_kernel<<<blocks, 256, 0, ctx.stream>>>(d_pt, m, d_out);
        check_cuda(cudaGetLastError(), "build_eq_table_small_kernel");
        return;
    }
    ARCHZKP_CHECK(m <= 36U);
    const uint32_t m_lo = m / 2U;
    const uint32_t m_hi = m - m_lo;
    const size_t n_lo = size_t(1) << m_lo;
    const size_t n_hi = size_t(1) << m_hi;
    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(d_pt, m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);
    const size_t n_total = size_t(1) << m;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n_total + 255ULL) / 256ULL, 65535ULL));
    kronecker_mul_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(ctx.d_eq_lo, ctx.d_eq_hi, m_lo, n_total, d_out);
    check_cuda(cudaGetLastError(), "kronecker_mul_ext_kernel");
}

__global__ __launch_bounds__(256) void zc_accum_block_sums_ext_k4_kernel(const ExtField* __restrict__ block_in,
                                                                         unsigned num_blocks,
                                                                         ExtField* __restrict__ accum_4) {
    __shared__ uint64_t s_red[4][8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    ExtField a3 = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += 256U) {
        a0 += block_in[4U * b + 0U];
        a1 += block_in[4U * b + 1U];
        a2 += block_in[4U * b + 2U];
        a3 += block_in[4U * b + 3U];
    }

    a0 = dev_warp_reduce_ext(a0);
    a1 = dev_warp_reduce_ext(a1);
    a2 = dev_warp_reduce_ext(a2);
    a3 = dev_warp_reduce_ext(a3);

    if (lane == 0U) {
        dev_store_smem_ext(s_red[0], warp, a0);
        dev_store_smem_ext(s_red[1], warp, a1);
        dev_store_smem_ext(s_red[2], warp, a2);
        dev_store_smem_ext(s_red[3], warp, a3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_red[0], lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_red[1], lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_red[2], lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_red[3], lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            accum_4[0] += b0;
            accum_4[1] += b1;
            accum_4[2] += b2;
            accum_4[3] += b3;
        }
    }
}

__global__ __launch_bounds__(256) void zc_fold_multi_fp_kernel(const Fp* __restrict__ in_fp,
                                                               size_t out_len,
                                                               uint32_t fold_bits,
                                                               const ExtField* __restrict__ d_w,
                                                               ExtField* __restrict__ out_ext) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const Fp v = in_fp[base + static_cast<size_t>(j)];
            if (v.v != 0ULL) {
                acc += dev_load_smem_ext(s_w, j) * v;
            }
        }
        out_ext[i] = acc;
    }
}

__global__ __launch_bounds__(256) void zc_fold_multi_ext_kernel(const ExtField* __restrict__ in_ext,
                                                                size_t out_len,
                                                                uint32_t fold_bits,
                                                                const ExtField* __restrict__ d_w,
                                                                ExtField* __restrict__ out_ext) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField v = in_ext[base + static_cast<size_t>(j)];
            if (!v.is_zero()) {
                acc += dev_load_smem_ext(s_w, j) * v;
            }
        }
        out_ext[i] = acc;
    }
}

// ============================================================================
// Core Folding & LogUp-GKR Layer Kernels (General + Fused Unit-P / Unit-Fp)
// ============================================================================

__global__ void fold_mle_ext_kernel(const ExtField* __restrict__ in_vals,
                                    size_t half,
                                    ExtField challenge,
                                    ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const ExtField v0 = in_vals[2 * i];
        const ExtField v1 = in_vals[2 * i + 1];
        out_vals[i] = v0 + challenge * (v1 - v0);
    }
}

__global__ void lift_fold_mle_fp_kernel(const Fp* __restrict__ in_vals,
                                        size_t half,
                                        ExtField challenge,
                                        ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const Fp v0 = in_vals[2 * i];
        const Fp v1 = in_vals[2 * i + 1];
        out_vals[i] = ExtField(v0) + challenge * (v1 - v0);
    }
}

__global__ void logup_gkr_fold4_kernel(const ExtField* __restrict__ p0_in,
                                       const ExtField* __restrict__ q0_in,
                                       const ExtField* __restrict__ p1_in,
                                       const ExtField* __restrict__ q1_in,
                                       size_t half,
                                       ExtField challenge,
                                       ExtField* __restrict__ p0_out,
                                       ExtField* __restrict__ q0_out,
                                       ExtField* __restrict__ p1_out,
                                       ExtField* __restrict__ q1_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const size_t i0 = 2 * i;
        const size_t i1 = i0 + 1;
        {
            const ExtField a = p0_in[i0];
            p0_out[i] = a + challenge * (p0_in[i1] - a);
        }
        {
            const ExtField a = q0_in[i0];
            q0_out[i] = a + challenge * (q0_in[i1] - a);
        }
        {
            const ExtField a = p1_in[i0];
            p1_out[i] = a + challenge * (p1_in[i1] - a);
        }
        {
            const ExtField a = q1_in[i0];
            q1_out[i] = a + challenge * (q1_in[i1] - a);
        }
    }
}

__global__ void logup_gkr_fold2_kernel(const ExtField* __restrict__ q0_in,
                                       const ExtField* __restrict__ q1_in,
                                       size_t half,
                                       ExtField challenge,
                                       ExtField* __restrict__ q0_out,
                                       ExtField* __restrict__ q1_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const size_t i0 = 2 * i;
        const size_t i1 = i0 + 1;
        {
            const ExtField a = q0_in[i0];
            q0_out[i] = a + challenge * (q0_in[i1] - a);
        }
        {
            const ExtField a = q1_in[i0];
            q1_out[i] = a + challenge * (q1_in[i1] - a);
        }
    }
}

// Multi-round LSB-first MLE fold (M = 2^fold_bits <= 64) using precomputed eq(gammas) weights in SMEM.
// Single live ExtField accumulator -> guaranteed 0 B stack frame and 0 B spills on sm_90a!
__global__ __launch_bounds__(256) void logup_gkr_fold_multi2_kernel(const ExtField* __restrict__ q0_in,
                                                                    const ExtField* __restrict__ q1_in,
                                                                    size_t out_len,
                                                                    uint32_t fold_bits,
                                                                    const ExtField* __restrict__ d_w,
                                                                    ExtField* __restrict__ q0_out,
                                                                    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q0_in[base + j];
            q0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q1_in[base + j];
            q1_out[i] = acc;
        }
    }
}

__global__ __launch_bounds__(256) void logup_gkr_fold_multi4_kernel(const ExtField* __restrict__ p0_in,
                                                                    const ExtField* __restrict__ q0_in,
                                                                    const ExtField* __restrict__ p1_in,
                                                                    const ExtField* __restrict__ q1_in,
                                                                    size_t out_len,
                                                                    uint32_t fold_bits,
                                                                    const ExtField* __restrict__ d_w,
                                                                    ExtField* __restrict__ p0_out,
                                                                    ExtField* __restrict__ q0_out,
                                                                    ExtField* __restrict__ p1_out,
                                                                    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const uint32_t m = 1U << fold_bits;
    if (threadIdx.x < m) {
        dev_store_smem_ext(s_w, threadIdx.x, d_w[threadIdx.x]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < out_len; i += stride) {
        const size_t base = i << fold_bits;
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * p0_in[base + j];
            p0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q0_in[base + j];
            q0_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * p1_in[base + j];
            p1_out[i] = acc;
        }
        {
            ExtField acc = ExtField::zero();
            for (uint32_t j = 0U; j < m; ++j) acc += dev_load_smem_ext(s_w, j) * q1_in[base + j];
            q1_out[i] = acc;
        }
    }
}

__global__ void logup_gkr_reduce_layer_kernel(const ExtField* __restrict__ p_in,
                                              const ExtField* __restrict__ q_in,
                                              size_t half,
                                              ExtField* __restrict__ p_out,
                                              ExtField* __restrict__ q_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t x = idx; x < half; x += stride) {
        const ExtField p0 = p_in[x];
        const ExtField q0 = q_in[x];
        const ExtField p1 = p_in[x + half];
        const ExtField q1 = q_in[x + half];
        p_out[x] = p0 * q1 + p1 * q0;
        q_out[x] = q0 * q1;
    }
}

// Algebraic linear-X factoring cuts Ext*Ext muls from 16 down to 12 per pair and drops register pressure!
//   t(X) = p0(X) + lambda * q0(X)  =>  t(2) = 2*t(1) - t(0)
//   F(X) = t(X) * q1(X) + p1(X) * q0(X)
__global__ __launch_bounds__(256) void logup_gkr_round_evals_kernel(const ExtField* __restrict__ p0,
                                                                    const ExtField* __restrict__ q0,
                                                                    const ExtField* __restrict__ p1,
                                                                    const ExtField* __restrict__ q1,
                                                                    const ExtField* __restrict__ eq_lo,
                                                                    const ExtField* __restrict__ eq_hi,
                                                                    size_t lo_mask,
                                                                    uint32_t log2_n_lo,
                                                                    size_t half,
                                                                    ExtField lambda_k,
                                                                    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        const size_t i0 = 2 * idx;
        const size_t i1 = i0 + 1;

        const ExtField q0_0 = q0[i0];
        const ExtField q0_1 = q0[i1];
        const ExtField q1_0 = q1[i0];
        const ExtField q1_1 = q1[i1];
        const ExtField p1_0 = p1[i0];
        const ExtField p1_1 = p1[i1];

        const ExtField t0 = p0[i0] + lambda_k * q0_0;
        const ExtField t1 = p0[i1] + lambda_k * q0_1;

        acc0 += w * (t0 * q1_0 + p1_0 * q0_0);
        acc1 += w * (t1 * q1_1 + p1_1 * q0_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
        acc2 += w * (t2 * q1_2 + p1_2 * q0_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// Fast unit-numerator (p0 == p1 == 1) round evaluator for bottom layer rounds r >= 1:
//   t(X) = 1 + lambda * q0(X)  =>  t(2) = 2*t(1) - t(0)
//   F(X) = q0(X) + t(X) * q1(X)   (50% less HBM reads, 9 Ext*Ext instead of 16!)
__global__ __launch_bounds__(256) void logup_gkr_round_evals_unit_p_kernel(const ExtField* __restrict__ q0,
                                                                           const ExtField* __restrict__ q1,
                                                                           const ExtField* __restrict__ eq_lo,
                                                                           const ExtField* __restrict__ eq_hi,
                                                                           size_t lo_mask,
                                                                           uint32_t log2_n_lo,
                                                                           size_t half,
                                                                           ExtField lambda_k,
                                                                           ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        const size_t i0 = 2 * idx;
        const size_t i1 = i0 + 1;

        const ExtField q0_0 = q0[i0];
        const ExtField q0_1 = q0[i1];
        const ExtField q1_0 = q1[i0];
        const ExtField q1_1 = q1[i1];

        ExtField t0 = lambda_k * q0_0;
        t0.c0 += Fp::one();
        ExtField t1 = lambda_k * q0_1;
        t1.c0 += Fp::one();

        acc0 += w * (q0_0 + t0 * q1_0);
        acc1 += w * (q0_1 + t1 * q1_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        acc2 += w * (q0_2 + t2 * q1_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// Fused multi-round fold + unit-p round evaluator for Phase-B streamed rounds r >= 1 (0 d_strip_f HBM3 round-trips, 0 spills!).
__global__ __launch_bounds__(256) void logup_gkr_fold_eval_multi2_kernel(
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ q1_in,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    size_t half,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const size_t base0 = (2ULL * idx) << fold_bits;
        const size_t base1 = base0 + static_cast<size_t>(m);

        ExtField q0_0 = ExtField::zero();
        ExtField q0_1 = ExtField::zero();
        ExtField q1_0 = ExtField::zero();
        ExtField q1_1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            q0_0 += ew * q0_in[base0 + j];
            q0_1 += ew * q0_in[base1 + j];
            q1_0 += ew * q1_in[base0 + j];
            q1_1 += ew * q1_in[base1 + j];
        }

        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        ExtField t0 = lambda_k * q0_0;
        t0.c0 += Fp::one();
        ExtField t1 = lambda_k * q0_1;
        t1.c0 += Fp::one();

        acc0 += w * (q0_0 + t0 * q1_0);
        acc1 += w * (q0_1 + t1 * q1_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        acc2 += w * (q0_2 + t2 * q1_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// Fused multi-round fold + general 4-array round evaluator for Phase-B streamed rounds r >= 1 (0 d_strip_f writes, 0 spills!).
__global__ __launch_bounds__(256) void logup_gkr_fold_eval_multi4_kernel(
    const ExtField* __restrict__ p0_in,
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ p1_in,
    const ExtField* __restrict__ q1_in,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    size_t half,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const size_t base0 = (2ULL * idx) << fold_bits;
        const size_t base1 = base0 + static_cast<size_t>(m);

        ExtField q0_0 = ExtField::zero();
        ExtField q0_1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            q0_0 += ew * q0_in[base0 + j];
            q0_1 += ew * q0_in[base1 + j];
        }

        ExtField t0 = lambda_k * q0_0;
        ExtField t1 = lambda_k * q0_1;
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            t0 += ew * p0_in[base0 + j];
            t1 += ew * p0_in[base1 + j];
        }

        ExtField q1_0 = ExtField::zero();
        ExtField q1_1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            q1_0 += ew * q1_in[base0 + j];
            q1_1 += ew * q1_in[base1 + j];
        }

        ExtField v0 = t0 * q1_0;
        ExtField v1 = t1 * q1_1;
        ExtField v2 = ((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0);

        ExtField p1_0 = ExtField::zero();
        ExtField p1_1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            p1_0 += ew * p1_in[base0 + j];
            p1_1 += ew * p1_in[base1 + j];
        }

        v0 += p1_0 * q0_0;
        v1 += p1_1 * q0_1;
        v2 += ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0);

        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        acc0 += w * v0;
        acc1 += w * v1;
        acc2 += w * v2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// Single-thread GPU fraction accumulator for Pass-1 root reduction (eliminates per-strip D2H + sync!).
__global__ void logup_gkr_accum_root_pair_kernel(const ExtField* __restrict__ d_sp,
                                                 const ExtField* __restrict__ d_sq,
                                                 ExtField* __restrict__ d_acc2) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        const ExtField ap = d_acc2[0];
        const ExtField aq = d_acc2[1];
        const ExtField sp = *d_sp;
        const ExtField sq = *d_sq;
        d_acc2[0] = ap * sq + sp * aq;
        d_acc2[1] = aq * sq;
    }
}

// ============================================================================
// GPU-Resident Gruen ZeroCheck RPN Evaluator Kernels (0 B Spills on sm_90a)
// ============================================================================

struct GpuZcColMeta {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    uint8_t is_fp = 0U;
    uint8_t has_lsb = 0U;
};

constexpr uint32_t kZcFactoredPairs = 32U;
constexpr uint32_t kZcFactoredMaxCols = 32U;
constexpr size_t kZcFactoredMaxTerms = 192U;

struct ZcFactoredTerm {
    ExtField coefficient;
    uint32_t col;
    uint32_t begin;
    uint32_t end;
};

struct ZcFactoredProgram {
    std::vector<uint8_t> columns;
    std::vector<ZcFactoredTerm> linear, quadratic, cubic;
    ExtField constant = ExtField::zero();
};

// Expand only bounded degree-2/3 programs, then factor common column prefixes.
// Term presence follows the bytecode structure, even for zero coefficients.
ZcFactoredProgram compile_zc_factored(std::span<const GpuPolyInst> prog, uint32_t degree, uint32_t n_priv) {
    if (degree != 2U && degree != 3U) return {};
    constexpr uint8_t end = UINT8_MAX;
    using Key = std::array<uint8_t, 3>;
    using Terms = std::map<Key, ExtField>;
    constexpr Key constant{end, end, end};
    std::vector<Terms> stack;
    stack.reserve(8U);
    std::array<Terms, 4> temps;
    auto pop = [&] {
        Terms rhs = std::move(stack.back());
        stack.pop_back();
        return rhs;
    };
    auto scale = [](Terms& terms, const ExtField& v) {
        for (auto& [key, c] : terms) c *= v;
    };
    auto multiply = [&](const Terms& a, const Terms& b, Terms& product) {
        auto append = [degree](Key& key, size_t& n, const Key& factors) {
            for (uint8_t col : factors) {
                if (col == end) break;
                if (n >= degree) return false;
                key[n++] = col;
            }
            return true;
        };
        for (const auto& [ka, ca] : a) {
            for (const auto& [kb, cb] : b) {
                Key key = constant;
                size_t n = 0;
                if (!append(key, n, ka) || !append(key, n, kb)) return false;
                std::sort(key.begin(), key.end());
                product[key] += ca * cb;
                if (product.size() > kZcFactoredMaxTerms) return false;
            }
        }
        return true;
    };
    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
            case GpuPolyOp::LOAD_PUB: {
                const uint8_t col = static_cast<uint8_t>(inst.arg + (inst.op == GpuPolyOp::LOAD_PUB ? n_priv : 0U));
                stack.push_back(Terms{{Key{col, end, end}, ExtField::one()}});
                break;
            }
            case GpuPolyOp::CONST_EXT:
            case GpuPolyOp::CONST_FP:
                stack.push_back(Terms{{constant, inst.op == GpuPolyOp::CONST_FP ? ExtField(inst.imm.c0) : inst.imm}});
                break;
            case GpuPolyOp::ADD:
            case GpuPolyOp::SUB:
            case GpuPolyOp::HORNER_STEP: {
                const Terms rhs = pop();
                auto& lhs = stack.back();
                if (inst.op == GpuPolyOp::HORNER_STEP) scale(lhs, inst.imm);
                for (const auto& [key, c] : rhs) {
                    lhs[key] += inst.op == GpuPolyOp::SUB ? -c : c;
                }
                break;
            }
            case GpuPolyOp::MUL:
            case GpuPolyOp::SQUARE: {
                Terms product;
                if (inst.op == GpuPolyOp::MUL) {
                    const Terms rhs = pop();
                    if (!multiply(stack.back(), rhs, product)) return {};
                } else if (!multiply(stack.back(), stack.back(), product)) {
                    return {};
                }
                stack.back() = std::move(product);
                break;
            }
            case GpuPolyOp::NEG:
            case GpuPolyOp::ONE_MINUS:
                for (auto& [key, c] : stack.back()) c = -c;
                if (inst.op == GpuPolyOp::ONE_MINUS) stack.back()[constant] += ExtField::one();
                break;
            case GpuPolyOp::DUP:
                stack.push_back(stack.back());
                break;
            case GpuPolyOp::SWAP:
                std::iter_swap(stack.end() - 1, stack.end() - 2);
                break;
            case GpuPolyOp::SCALE_FP:
                for (auto& [key, c] : stack.back()) c *= inst.imm.c0;
                break;
            case GpuPolyOp::ADD_FP:
                stack.back()[constant] += ExtField(inst.imm.c0);
                break;
            case GpuPolyOp::STORE_TMP:
                temps[inst.arg] = pop();
                break;
            case GpuPolyOp::LOAD_TMP:
                stack.push_back(temps[inst.arg]);
                break;
        }
        if (!stack.empty() && stack.back().size() > kZcFactoredMaxTerms) return {};
    }

    ZcFactoredProgram result;
    std::array<uint8_t, CudaZeroCheckSession::kMaxPrivCols + CudaZeroCheckSession::kMaxPubCols> ids;
    ids.fill(end);
    auto column = [&](uint8_t c) {
        if (ids[c] == end) {
            ids[c] = static_cast<uint8_t>(result.columns.size());
            result.columns.push_back(c);
        }
        return ids[c];
    };
    const auto& poly = stack.back();
    auto it = poly.begin();
    while (it != poly.end() && it->first[0] != end) {
        const uint8_t a = it->first[0];
        ZcFactoredTerm linear{ExtField::zero(), column(a), static_cast<uint32_t>(result.quadratic.size()), 0U};
        do {
            const uint8_t b = it->first[1];
            if (b == end) {
                linear.coefficient = it->second;
                ++it;
                break;
            }
            ZcFactoredTerm quadratic{ExtField::zero(), column(b), static_cast<uint32_t>(result.cubic.size()), 0U};
            do {
                const uint8_t c = it->first[2];
                if (c == end) {
                    quadratic.coefficient = it->second;
                } else {
                    result.cubic.push_back({it->second, column(c), 0U, 0U});
                }
                ++it;
            } while (it != poly.end() && it->first[0] == a && it->first[1] == b);
            quadratic.end = static_cast<uint32_t>(result.cubic.size());
            result.quadratic.push_back(quadratic);
        } while (it != poly.end() && it->first[0] == a);
        linear.end = static_cast<uint32_t>(result.quadratic.size());
        result.linear.push_back(linear);
    }
    if (it != poly.end()) result.constant = it->second;
    if (result.columns.size() > kZcFactoredMaxCols || result.quadratic.empty() ||
        result.linear.size() + result.quadratic.size() + result.cubic.size() > prog.size()) {
        return {};
    }
    return result;
}

__device__ __forceinline__ void zc_store_factored_value(uint64_t* dst, unsigned lane, const ExtField& v) {
    dst[lane] = v.c0.v;
    dst[kZcFactoredPairs + lane] = v.c1.v;
    dst[2U * kZcFactoredPairs + lane] = v.c2.v;
}

__device__ __forceinline__ ExtField zc_load_factored_value(const uint64_t* src, unsigned lane) {
    return ExtField(Fp::from_raw_unchecked(src[lane]),
                    Fp::from_raw_unchecked(src[kZcFactoredPairs + lane]),
                    Fp::from_raw_unchecked(src[2U * kZcFactoredPairs + lane]));
}

template <uint32_t Degree>
__device__ __forceinline__ void zc_store_factored_component(uint64_t* dst, Fp a, Fp b) {
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    dst[0] = a.v;
    dst[plane] = b.v;
    const Fp step = b - a;
    dst[2U * plane] = (b + step).v;
    if constexpr (Degree == 3U) dst[3U * plane] = (b + step + step).v;
}

// Each warp evaluates one interpolation point. Stage every folded column pair
// once into a component-major layout, with no indexed thread-local arrays.
template <bool IsEqMode, uint32_t Degree>
__global__ __launch_bounds__((Degree + 1U) * kZcFactoredPairs) void zc_factored_ext_kernel(
    const GpuZcColMeta* priv_meta, uint32_t n_priv, const GpuZcColMeta* pub_meta,
    const uint8_t* columns, uint32_t n_cols, const ZcFactoredTerm* linear, uint32_t n_linear,
    const ZcFactoredTerm* quadratic, const ZcFactoredTerm* cubic, ExtField constant,
    const ExtField* eq_lo, const ExtField* eq_hi, size_t lo_mask, uint32_t log2_n_lo,
    size_t half_dom, ExtField* block_out) {
    extern __shared__ uint64_t s_values[];
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    constexpr unsigned column_stride = (Degree + 1U) * plane;
    const unsigned lane = threadIdx.x & (kZcFactoredPairs - 1U);
    const unsigned k = threadIdx.x / kZcFactoredPairs;
    const size_t stride = static_cast<size_t>(gridDim.x) * kZcFactoredPairs;
    uint64_t* const columns_smem = s_values + (IsEqMode ? plane : 0U);
    const uint64_t* const vals = columns_smem + k * plane;
    ExtField acc = ExtField::zero();
    for (size_t base = static_cast<size_t>(blockIdx.x) * kZcFactoredPairs; base < half_dom; base += stride) {
        const size_t i = base + lane;
        if (i < half_dom) {
            for (uint32_t c = k; c < n_cols; c += Degree + 1U) {
                const uint32_t col = columns[c];
                const auto& m = col < n_priv ? priv_meta[col] : pub_meta[col - n_priv];
                const uint64_t j = dev_compact_bits_fast(i, m.desc) << m.has_lsb;
                const uint64_t j1 = j + m.has_lsb;
                uint64_t* dst = columns_smem + c * column_stride + lane;
                if (m.is_fp != 0U) {
                    zc_store_factored_component<Degree>(dst, m.fp_ptr[j], m.fp_ptr[j1]);
                    for (unsigned point = 0; point <= Degree; ++point) {
                        dst[point * plane + kZcFactoredPairs] = 0ULL;
                        dst[point * plane + 2U * kZcFactoredPairs] = 0ULL;
                    }
                } else {
                    const ExtField* a = m.ext_ptr + j;
                    const ExtField* b = m.ext_ptr + j1;
                    zc_store_factored_component<Degree>(dst, a->c0, b->c0);
                    zc_store_factored_component<Degree>(dst + kZcFactoredPairs, a->c1, b->c1);
                    zc_store_factored_component<Degree>(dst + 2U * kZcFactoredPairs, a->c2, b->c2);
                }
            }
            if constexpr (IsEqMode) {
                // All interpolation warps use this tile of split equality weights.
                if (k == 0U) zc_store_factored_value(s_values, lane, eq_lo[i & lo_mask] * eq_hi[i >> log2_n_lo]);
            }
        }
        __syncthreads();
        if (i < half_dom) {
            ExtField f = constant;
#pragma unroll 1
            for (uint32_t na = 0; na < n_linear; ++na) {
                const auto& a = linear[na];
                ExtField fa = a.coefficient;
#pragma unroll 1
                for (uint32_t nb = a.begin; nb < a.end; ++nb) {
                    const auto& b = quadratic[nb];
                    ExtField fb = b.coefficient;
                    if constexpr (Degree == 3U) {
#pragma unroll 1
                        for (uint32_t nc = b.begin; nc < b.end; ++nc) {
                            const auto& c = cubic[nc];
                            fb += c.coefficient * zc_load_factored_value(vals + c.col * column_stride, lane);
                        }
                    }
                    fa += fb * zc_load_factored_value(vals + b.col * column_stride, lane);
                }
                f += fa * zc_load_factored_value(vals + a.col * column_stride, lane);
            }
            if constexpr (IsEqMode) f *= zc_load_factored_value(s_values, lane);
            acc += f;
        }
        __syncthreads();
    }
    acc = dev_warp_reduce_ext(acc);
    if (lane == 0U) {
        block_out[4U * blockIdx.x + k] = acc;
        if constexpr (Degree == 2U) {
            if (k == 0U) block_out[4U * blockIdx.x + 3U] = ExtField::zero();
        }
    }
}

template <bool IsEqMode, uint32_t Degree>
bool zc_factored_set_smem(size_t bytes) {
    if (bytes <= (48ULL << 10U)) return true;
    int device = 0, max_bytes = 0;
    check_cuda(cudaGetDevice(&device), "zc factored get device");
    if (cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (bytes > static_cast<size_t>(max_bytes)) return false;
    constexpr size_t max_required = (kZcFactoredMaxCols * (Degree + 1U) + (IsEqMode ? 1U : 0U)) *
        kZcFactoredPairs * sizeof(ExtField);
    const int opt_in = std::min(max_bytes, static_cast<int>(max_required));
    if (cudaFuncSetAttribute(zc_factored_ext_kernel<IsEqMode, Degree>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, opt_in) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// Compact 16-byte instruction for pure-Fp & Horner-batched pure-Fp Round 0 kernels
struct GpuPolyInstFp {
    uint8_t op = 0U;
    uint32_t arg = 0U;
    Fp imm_fp = Fp::zero();
};

static constexpr uint8_t kOpHornerEmitFirstPair = 17U;
static constexpr uint8_t kOpHornerEmitRel = 18U;
static constexpr size_t kMaxHornerRels = 32U;

// Pure-register 8-slot stack (scalar fields s0..s7 -> zero local-memory spills!)
struct RegStack8Ext {
    ExtField s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(const ExtField& v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ ExtField pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ ExtField peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Ext {
    ExtField t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, const ExtField& v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ ExtField load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

struct RegStack8Fp {
    Fp s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(Fp v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ Fp pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ Fp peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Fp {
    Fp t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, Fp v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ Fp load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

__device__ __forceinline__ ExtField dev_load_zc_col_ext(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.is_fp != 0U) {
        if (m.has_lsb == 0U) {
            return ExtField(m.fp_ptr[cidx]);
        }
        if (k == 0U) return ExtField(m.fp_ptr[2ULL * cidx]);
        if (k == 1U) return ExtField(m.fp_ptr[2ULL * cidx + 1ULL]);
        const Fp v0 = m.fp_ptr[2ULL * cidx];
        const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
        const Fp d = v1 - v0;
        return (k == 2U) ? ExtField(v1 + d) : ExtField(v1 + d + d);
    }
    if (m.has_lsb == 0U) {
        return m.ext_ptr[cidx];
    }
    if (k == 0U) return m.ext_ptr[2ULL * cidx];
    if (k == 1U) return m.ext_ptr[2ULL * cidx + 1ULL];
    const ExtField v0 = m.ext_ptr[2ULL * cidx];
    const ExtField v1 = m.ext_ptr[2ULL * cidx + 1ULL];
    const ExtField d = v1 - v0;
    return (k == 2U) ? (v1 + d) : (v1 + d + d);
}

__device__ __forceinline__ Fp dev_load_zc_col_fp(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.has_lsb == 0U) {
        return m.fp_ptr[cidx];
    }
    if (k == 0U) return m.fp_ptr[2ULL * cidx];
    if (k == 1U) return m.fp_ptr[2ULL * cidx + 1ULL];
    const Fp v0 = m.fp_ptr[2ULL * cidx];
    const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
    const Fp d = v1 - v0;
    return (k == 2U) ? (v1 + d) : (v1 + d + d);
}

// Single shared ExtField*ExtField multiplier inside RPN loop + __shared__ hoisted metadata/program (0 B spills!)
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_ext_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                              uint32_t n_priv,
                                                              const GpuZcColMeta* __restrict__ pub_meta,
                                                              uint32_t n_pub,
                                                              const GpuPolyInst* __restrict__ prog,
                                                              uint32_t prog_len,
                                                              uint32_t degree,
                                                              const ExtField* __restrict__ eq_lo,
                                                              const ExtField* __restrict__ eq_hi,
                                                              size_t lo_mask,
                                                              uint32_t log2_n_lo,
                                                              size_t half_dom,
                                                              ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInst s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Ext st{};
            TmpBank4Ext tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInst inst = s_prog[pc];
                bool do_mul = false;
                bool has_add = false;
                ExtField mul_a = ExtField::zero();
                ExtField mul_b = ExtField::zero();
                ExtField mul_add = ExtField::zero();

                switch (inst.op) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_ext(s_priv[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_ext(s_pub[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_EXT:
                        st.push(inst.imm);
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(ExtField(inst.imm.c0));
                        break;
                    case GpuPolyOp::ADD: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL:
                        mul_b = st.pop();
                        mul_a = st.pop();
                        do_mul = true;
                        break;
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE:
                        mul_a = st.pop();
                        mul_b = mul_a;
                        do_mul = true;
                        break;
                    case GpuPolyOp::ONE_MINUS:
                        st.push(ExtField::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm.c0);
                        break;
                    case GpuPolyOp::ADD_FP: {
                        ExtField a = st.pop();
                        a.c0 += inst.imm.c0;
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::HORNER_STEP:
                        mul_add = st.pop();
                        mul_a = st.pop();
                        mul_b = inst.imm;
                        do_mul = true;
                        has_add = true;
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                }
                if (do_mul) {
                    ExtField prod = mul_a * mul_b;
                    if (has_add) prod += mul_add;
                    st.push(prod);
                }
            }

            ExtField val = st.pop();
            if constexpr (IsEqMode) {
                val = w * val;
            }
            if (k == 0U) acc0 += val;
            else if (k == 1U) acc1 += val;
            else if (k == 2U) acc2 += val;
            else acc3 += val;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Fast Delayed-Extension Pure-Fp RPN Kernel (compact 16 B bytecode in smem, 0 B spills on sm_90a!)
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                             uint32_t n_priv,
                                                             const GpuZcColMeta* __restrict__ pub_meta,
                                                             uint32_t n_pub,
                                                             const GpuPolyInstFp* __restrict__ prog,
                                                             uint32_t prog_len,
                                                             uint32_t degree,
                                                             const ExtField* __restrict__ eq_lo,
                                                             const ExtField* __restrict__ eq_hi,
                                                             size_t lo_mask,
                                                             uint32_t log2_n_lo,
                                                             size_t half_dom,
                                                             ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_vals[4U * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Fp st{};
            TmpBank4Fp tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInstFp inst = s_prog[pc];
                switch (static_cast<GpuPolyOp>(inst.op)) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_fp(s_priv[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_fp(s_pub[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(inst.imm_fp);
                        break;
                    case GpuPolyOp::ADD: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a * b);
                        break;
                    }
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE: {
                        const Fp a = st.pop();
                        st.push(a * a);
                        break;
                    }
                    case GpuPolyOp::ONE_MINUS:
                        st.push(Fp::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm_fp);
                        break;
                    case GpuPolyOp::ADD_FP:
                        st.push(st.pop() + inst.imm_fp);
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                    default:
                        break;
                }
            }

            s_vals[(k << 8U) + tid] = st.pop().v;
        }

        const Fp v0 = Fp::from_raw_unchecked(s_vals[(0U << 8U) + tid]);
        const Fp v1 = Fp::from_raw_unchecked(s_vals[(1U << 8U) + tid]);
        const Fp v2 = (degree >= 2U) ? Fp::from_raw_unchecked(s_vals[(2U << 8U) + tid]) : Fp::zero();
        const Fp v3 = (degree >= 3U) ? Fp::from_raw_unchecked(s_vals[(3U << 8U) + tid]) : Fp::zero();

        if constexpr (IsEqMode) {
            if ((v0.v | v1.v | v2.v | v3.v) != 0ULL) {
                const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
                if (v0.v != 0ULL) acc0 += w * v0;
                if (v1.v != 0ULL) acc1 += w * v1;
                if (v2.v != 0ULL) acc2 += w * v2;
                if (v3.v != 0ULL) acc3 += w * v3;
            }
        } else {
            acc0.c0 += v0;
            acc1.c0 += v1;
            acc2.c0 += v2;
            acc3.c0 += v3;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Fast Delayed-Extension Horner-Batched Pure-Fp Kernel (for ZC[3,6,7,10..17] Round 0!):
// Evaluates every relation R_m in pure 64-bit Fp and accumulates W[m]*R_m via Ext*Fp ONLY when R_m != 0!
// 100% sound & bit-exact for both honest and dishonest witnesses, 0 Ext*Ext inside RPN, 0 B spills!
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_horner_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                    uint32_t n_priv,
                                                                    const GpuZcColMeta* __restrict__ pub_meta,
                                                                    uint32_t n_pub,
                                                                    const GpuPolyInstFp* __restrict__ prog,
                                                                    uint32_t prog_len,
                                                                    const ExtField* __restrict__ weights,
                                                                    uint32_t num_weights,
                                                                    uint32_t degree,
                                                                    const ExtField* __restrict__ eq_lo,
                                                                    const ExtField* __restrict__ eq_hi,
                                                                    size_t lo_mask,
                                                                    uint32_t log2_n_lo,
                                                                    size_t half_dom,
                                                                    ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_weights[kMaxHornerRels * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    if (tid < num_weights) dev_store_smem_ext(s_weights, tid, weights[tid]);
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Fp st{};
            TmpBank4Fp tmps{};
            ExtField val = ExtField::zero();

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInstFp inst = s_prog[pc];
                const uint8_t op = inst.op;
                if (op == kOpHornerEmitFirstPair) {
                    const Fp r1 = st.pop();
                    const Fp r0 = st.pop();
                    if (r0.v != 0ULL) val += dev_load_smem_ext(s_weights, 0U) * r0;
                    if (r1.v != 0ULL) val += dev_load_smem_ext(s_weights, 1U) * r1;
                } else if (op == kOpHornerEmitRel) {
                    const Fp rm = st.pop();
                    if (rm.v != 0ULL) val += dev_load_smem_ext(s_weights, inst.arg) * rm;
                } else {
                    switch (static_cast<GpuPolyOp>(op)) {
                        case GpuPolyOp::LOAD_PRIV:
                            st.push(dev_load_zc_col_fp(s_priv[inst.arg], x, k));
                            break;
                        case GpuPolyOp::LOAD_PUB:
                            st.push(dev_load_zc_col_fp(s_pub[inst.arg], x, k));
                            break;
                        case GpuPolyOp::CONST_FP:
                            st.push(inst.imm_fp);
                            break;
                        case GpuPolyOp::ADD: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a + b);
                            break;
                        }
                        case GpuPolyOp::SUB: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a - b);
                            break;
                        }
                        case GpuPolyOp::MUL: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(a * b);
                            break;
                        }
                        case GpuPolyOp::NEG:
                            st.push(-st.pop());
                            break;
                        case GpuPolyOp::DUP:
                            st.push(st.peek());
                            break;
                        case GpuPolyOp::SWAP: {
                            const Fp b = st.pop();
                            const Fp a = st.pop();
                            st.push(b);
                            st.push(a);
                            break;
                        }
                        case GpuPolyOp::SQUARE: {
                            const Fp a = st.pop();
                            st.push(a * a);
                            break;
                        }
                        case GpuPolyOp::ONE_MINUS:
                            st.push(Fp::one() - st.pop());
                            break;
                        case GpuPolyOp::SCALE_FP:
                            st.push(st.pop() * inst.imm_fp);
                            break;
                        case GpuPolyOp::ADD_FP:
                            st.push(st.pop() + inst.imm_fp);
                            break;
                        case GpuPolyOp::STORE_TMP:
                            tmps.store(inst.arg, st.pop());
                            break;
                        case GpuPolyOp::LOAD_TMP:
                            st.push(tmps.load(inst.arg));
                            break;
                        default:
                            break;
                    }
                }
            }

            if (!val.is_zero()) {
                if constexpr (IsEqMode) {
                    val = w * val;
                }
                if (k == 0U) acc0 += val;
                else if (k == 1U) acc1 += val;
                else if (k == 2U) acc2 += val;
                else acc3 += val;
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Pure-register 1-pass multi-point Fp vector (evaluates k=0..Deg simultaneously with 1x global loads!)
template <uint32_t Deg>
struct FpVec;

template <>
struct FpVec<1U> {
    Fp v0 = Fp::zero();
    Fp v1 = Fp::zero();
};

template <>
struct FpVec<2U> {
    Fp v0 = Fp::zero();
    Fp v1 = Fp::zero();
    Fp v2 = Fp::zero();
};

template <>
struct FpVec<3U> {
    Fp v0 = Fp::zero();
    Fp v1 = Fp::zero();
    Fp v2 = Fp::zero();
    Fp v3 = Fp::zero();
};

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_const(Fp c) {
    FpVec<Deg> r{};
    r.v0 = c;
    r.v1 = c;
    if constexpr (Deg >= 2U) r.v2 = c;
    if constexpr (Deg >= 3U) r.v3 = c;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_add(const FpVec<Deg>& a, const FpVec<Deg>& b) {
    FpVec<Deg> r{};
    r.v0 = a.v0 + b.v0;
    r.v1 = a.v1 + b.v1;
    if constexpr (Deg >= 2U) r.v2 = a.v2 + b.v2;
    if constexpr (Deg >= 3U) r.v3 = a.v3 + b.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_sub(const FpVec<Deg>& a, const FpVec<Deg>& b) {
    FpVec<Deg> r{};
    r.v0 = a.v0 - b.v0;
    r.v1 = a.v1 - b.v1;
    if constexpr (Deg >= 2U) r.v2 = a.v2 - b.v2;
    if constexpr (Deg >= 3U) r.v3 = a.v3 - b.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_mul(const FpVec<Deg>& a, const FpVec<Deg>& b) {
    FpVec<Deg> r{};
    r.v0 = a.v0 * b.v0;
    r.v1 = a.v1 * b.v1;
    if constexpr (Deg >= 2U) r.v2 = a.v2 * b.v2;
    if constexpr (Deg >= 3U) r.v3 = a.v3 * b.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_neg(const FpVec<Deg>& a) {
    FpVec<Deg> r{};
    r.v0 = -a.v0;
    r.v1 = -a.v1;
    if constexpr (Deg >= 2U) r.v2 = -a.v2;
    if constexpr (Deg >= 3U) r.v3 = -a.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_sq(const FpVec<Deg>& a) {
    FpVec<Deg> r{};
    r.v0 = a.v0 * a.v0;
    r.v1 = a.v1 * a.v1;
    if constexpr (Deg >= 2U) r.v2 = a.v2 * a.v2;
    if constexpr (Deg >= 3U) r.v3 = a.v3 * a.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_one_minus(const FpVec<Deg>& a) {
    FpVec<Deg> r{};
    r.v0 = Fp::one() - a.v0;
    r.v1 = Fp::one() - a.v1;
    if constexpr (Deg >= 2U) r.v2 = Fp::one() - a.v2;
    if constexpr (Deg >= 3U) r.v3 = Fp::one() - a.v3;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_scale(const FpVec<Deg>& a, Fp c) {
    FpVec<Deg> r{};
    r.v0 = a.v0 * c;
    r.v1 = a.v1 * c;
    if constexpr (Deg >= 2U) r.v2 = a.v2 * c;
    if constexpr (Deg >= 3U) r.v3 = a.v3 * c;
    return r;
}

template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> fpvec_add_fp(const FpVec<Deg>& a, Fp c) {
    FpVec<Deg> r{};
    r.v0 = a.v0 + c;
    r.v1 = a.v1 + c;
    if constexpr (Deg >= 2U) r.v2 = a.v2 + c;
    if constexpr (Deg >= 3U) r.v3 = a.v3 + c;
    return r;
}

// Load (v0, v1) ONCE per thread and extrapolate v2 = 2*v1 - v0, v3 = 3*v1 - 2*v0 in registers!
template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> dev_load_zc_col_fp_vec(const GpuZcColMeta& m, uint64_t x) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    FpVec<Deg> out{};
    if (m.has_lsb == 0U) {
        const Fp v = m.fp_ptr[cidx];
        out.v0 = v;
        out.v1 = v;
        if constexpr (Deg >= 2U) out.v2 = v;
        if constexpr (Deg >= 3U) out.v3 = v;
        return out;
    }
    const Fp v0 = m.fp_ptr[2ULL * cidx];
    const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
    out.v0 = v0;
    out.v1 = v1;
    if constexpr (Deg >= 2U) {
        const Fp d = v1 - v0;
        out.v2 = v1 + d;
        if constexpr (Deg >= 3U) {
            out.v3 = out.v2 + d;
        }
    }
    return out;
}

template <uint32_t Deg>
struct RegStack6FpVec {
    FpVec<Deg> s0, s1, s2, s3, s4, s5;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(const FpVec<Deg>& v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else s5 = v;
        ++sp;
    }

    __device__ __forceinline__ FpVec<Deg> pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        return s5;
    }

    __device__ __forceinline__ FpVec<Deg> peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        return s5;
    }
};

template <uint32_t Deg>
struct TmpBank4FpVec {
    FpVec<Deg> t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, const FpVec<Deg>& v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ FpVec<Deg> load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

// 1-Pass Vectorized Pure-Fp RPN Kernel (loads each column ONCE for all k=0..Deg, 0 B spills!)
template <bool IsEqMode, uint32_t Deg>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_vec_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                 uint32_t n_priv,
                                                                 const GpuZcColMeta* __restrict__ pub_meta,
                                                                 uint32_t n_pub,
                                                                 const GpuPolyInstFp* __restrict__ prog,
                                                                 uint32_t prog_len,
                                                                 const ExtField* __restrict__ eq_lo,
                                                                 const ExtField* __restrict__ eq_hi,
                                                                 size_t lo_mask,
                                                                 uint32_t log2_n_lo,
                                                                 size_t half_dom,
                                                                 ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        RegStack6FpVec<Deg> st{};
        TmpBank4FpVec<Deg> tmps{};

#pragma unroll 1
        for (uint32_t pc = 0U; pc < prog_len; ++pc) {
            const GpuPolyInstFp inst = s_prog[pc];
            switch (static_cast<GpuPolyOp>(inst.op)) {
                case GpuPolyOp::LOAD_PRIV:
                    st.push(dev_load_zc_col_fp_vec<Deg>(s_priv[inst.arg], x));
                    break;
                case GpuPolyOp::LOAD_PUB:
                    st.push(dev_load_zc_col_fp_vec<Deg>(s_pub[inst.arg], x));
                    break;
                case GpuPolyOp::CONST_FP:
                    st.push(fpvec_const<Deg>(inst.imm_fp));
                    break;
                case GpuPolyOp::ADD: {
                    const FpVec<Deg> b = st.pop();
                    const FpVec<Deg> a = st.pop();
                    st.push(fpvec_add<Deg>(a, b));
                    break;
                }
                case GpuPolyOp::SUB: {
                    const FpVec<Deg> b = st.pop();
                    const FpVec<Deg> a = st.pop();
                    st.push(fpvec_sub<Deg>(a, b));
                    break;
                }
                case GpuPolyOp::MUL: {
                    const FpVec<Deg> b = st.pop();
                    const FpVec<Deg> a = st.pop();
                    st.push(fpvec_mul<Deg>(a, b));
                    break;
                }
                case GpuPolyOp::NEG:
                    st.push(fpvec_neg<Deg>(st.pop()));
                    break;
                case GpuPolyOp::DUP:
                    st.push(st.peek());
                    break;
                case GpuPolyOp::SWAP: {
                    const FpVec<Deg> b = st.pop();
                    const FpVec<Deg> a = st.pop();
                    st.push(b);
                    st.push(a);
                    break;
                }
                case GpuPolyOp::SQUARE:
                    st.push(fpvec_sq<Deg>(st.pop()));
                    break;
                case GpuPolyOp::ONE_MINUS:
                    st.push(fpvec_one_minus<Deg>(st.pop()));
                    break;
                case GpuPolyOp::SCALE_FP:
                    st.push(fpvec_scale<Deg>(st.pop(), inst.imm_fp));
                    break;
                case GpuPolyOp::ADD_FP:
                    st.push(fpvec_add_fp<Deg>(st.pop(), inst.imm_fp));
                    break;
                case GpuPolyOp::STORE_TMP:
                    tmps.store(inst.arg, st.pop());
                    break;
                case GpuPolyOp::LOAD_TMP:
                    st.push(tmps.load(inst.arg));
                    break;
                default:
                    break;
            }
        }

        const FpVec<Deg> val = st.pop();
        if constexpr (IsEqMode) {
            bool any_nz = (val.v0.v != 0ULL) || (val.v1.v != 0ULL);
            if constexpr (Deg >= 2U) any_nz = any_nz || (val.v2.v != 0ULL);
            if constexpr (Deg >= 3U) any_nz = any_nz || (val.v3.v != 0ULL);
            if (any_nz) {
                const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
                if (val.v0.v != 0ULL) acc0 += w * val.v0;
                if (val.v1.v != 0ULL) acc1 += w * val.v1;
                if constexpr (Deg >= 2U) {
                    if (val.v2.v != 0ULL) acc2 += w * val.v2;
                }
                if constexpr (Deg >= 3U) {
                    if (val.v3.v != 0ULL) acc3 += w * val.v3;
                }
            }
        } else {
            acc0.c0 += val.v0;
            acc1.c0 += val.v1;
            if constexpr (Deg >= 2U) acc2.c0 += val.v2;
            if constexpr (Deg >= 3U) acc3.c0 += val.v3;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    if constexpr (Deg >= 2U) acc2 = dev_warp_reduce_ext(acc2);
    if constexpr (Deg >= 3U) acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        if constexpr (Deg >= 2U) dev_store_smem_ext(s_f2, warp, acc2);
        if constexpr (Deg >= 3U) dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        ExtField b2 = ExtField::zero();
        ExtField b3 = ExtField::zero();
        if constexpr (Deg >= 2U) {
            b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
            b2 = dev_warp_reduce_ext(b2);
        }
        if constexpr (Deg >= 3U) {
            b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
            b3 = dev_warp_reduce_ext(b3);
        }
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

__device__ __forceinline__ void dev_accum_smem_ext_slot(uint64_t* s_acc,
                                                        uint32_t k,
                                                        unsigned tid,
                                                        const ExtField& delta) {
    const uint32_t base = (k * 3U) << 8U;
    const Fp c0 = Fp::from_raw_unchecked(s_acc[base + (0U << 8U) + tid]) + delta.c0;
    const Fp c1 = Fp::from_raw_unchecked(s_acc[base + (1U << 8U) + tid]) + delta.c1;
    const Fp c2 = Fp::from_raw_unchecked(s_acc[base + (2U << 8U) + tid]) + delta.c2;
    s_acc[base + (0U << 8U) + tid] = c0.v;
    s_acc[base + (1U << 8U) + tid] = c1.v;
    s_acc[base + (2U << 8U) + tid] = c2.v;
}

template <uint32_t Deg>
__device__ __forceinline__ void dev_horner_emit_rel_vec(const FpVec<Deg>& r,
                                                        uint32_t w_idx,
                                                        const uint64_t* s_weights,
                                                        ExtField& val0,
                                                        ExtField& val1,
                                                        ExtField& val2,
                                                        ExtField& val3) {
    bool any_nz = (r.v0.v != 0ULL) || (r.v1.v != 0ULL);
    if constexpr (Deg >= 2U) any_nz = any_nz || (r.v2.v != 0ULL);
    if constexpr (Deg >= 3U) any_nz = any_nz || (r.v3.v != 0ULL);
    if (!any_nz) return;
    const ExtField wm = dev_load_smem_ext(s_weights, w_idx);
    if (r.v0.v != 0ULL) val0 += wm * r.v0;
    if (r.v1.v != 0ULL) val1 += wm * r.v1;
    if constexpr (Deg >= 2U) {
        if (r.v2.v != 0ULL) val2 += wm * r.v2;
    }
    if constexpr (Deg >= 3U) {
        if (r.v3.v != 0ULL) val3 += wm * r.v3;
    }
}

// 1-Pass Vectorized Horner-Batched Pure-Fp Kernel (loads each column ONCE for all k=0..Deg, 0 B spills!)
template <bool IsEqMode, uint32_t Deg>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_horner_vec_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                        uint32_t n_priv,
                                                                        const GpuZcColMeta* __restrict__ pub_meta,
                                                                        uint32_t n_pub,
                                                                        const GpuPolyInstFp* __restrict__ prog,
                                                                        uint32_t prog_len,
                                                                        const ExtField* __restrict__ weights,
                                                                        uint32_t num_weights,
                                                                        const ExtField* __restrict__ eq_lo,
                                                                        const ExtField* __restrict__ eq_hi,
                                                                        size_t lo_mask,
                                                                        uint32_t log2_n_lo,
                                                                        size_t half_dom,
                                                                        ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_weights[kMaxHornerRels * 3];
    __shared__ uint64_t s_acc[(Deg + 1U) * 3U * 256U];
    __shared__ uint64_t s_f0[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    if (tid < num_weights) dev_store_smem_ext(s_weights, tid, weights[tid]);
#pragma unroll
    for (uint32_t j = 0U; j < (Deg + 1U) * 3U; ++j) {
        s_acc[(j << 8U) + tid] = 0ULL;
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        RegStack6FpVec<Deg> st{};
        TmpBank4FpVec<Deg> tmps{};
        ExtField val0 = ExtField::zero();
        ExtField val1 = ExtField::zero();
        ExtField val2 = ExtField::zero();
        ExtField val3 = ExtField::zero();

#pragma unroll 1
        for (uint32_t pc = 0U; pc < prog_len; ++pc) {
            const GpuPolyInstFp inst = s_prog[pc];
            const uint8_t op = inst.op;
            if (op == kOpHornerEmitFirstPair) {
                const FpVec<Deg> r1 = st.pop();
                const FpVec<Deg> r0 = st.pop();
                dev_horner_emit_rel_vec<Deg>(r0, 0U, s_weights, val0, val1, val2, val3);
                dev_horner_emit_rel_vec<Deg>(r1, 1U, s_weights, val0, val1, val2, val3);
            } else if (op == kOpHornerEmitRel) {
                const FpVec<Deg> rm = st.pop();
                dev_horner_emit_rel_vec<Deg>(rm, inst.arg, s_weights, val0, val1, val2, val3);
            } else {
                switch (static_cast<GpuPolyOp>(op)) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_fp_vec<Deg>(s_priv[inst.arg], x));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_fp_vec<Deg>(s_pub[inst.arg], x));
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(fpvec_const<Deg>(inst.imm_fp));
                        break;
                    case GpuPolyOp::ADD: {
                        const FpVec<Deg> b = st.pop();
                        const FpVec<Deg> a = st.pop();
                        st.push(fpvec_add<Deg>(a, b));
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const FpVec<Deg> b = st.pop();
                        const FpVec<Deg> a = st.pop();
                        st.push(fpvec_sub<Deg>(a, b));
                        break;
                    }
                    case GpuPolyOp::MUL: {
                        const FpVec<Deg> b = st.pop();
                        const FpVec<Deg> a = st.pop();
                        st.push(fpvec_mul<Deg>(a, b));
                        break;
                    }
                    case GpuPolyOp::NEG:
                        st.push(fpvec_neg<Deg>(st.pop()));
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const FpVec<Deg> b = st.pop();
                        const FpVec<Deg> a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE:
                        st.push(fpvec_sq<Deg>(st.pop()));
                        break;
                    case GpuPolyOp::ONE_MINUS:
                        st.push(fpvec_one_minus<Deg>(st.pop()));
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(fpvec_scale<Deg>(st.pop(), inst.imm_fp));
                        break;
                    case GpuPolyOp::ADD_FP:
                        st.push(fpvec_add_fp<Deg>(st.pop(), inst.imm_fp));
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                    default:
                        break;
                }
            }
        }

        if constexpr (IsEqMode) {
            bool any_nz = !val0.is_zero() || !val1.is_zero();
            if constexpr (Deg >= 2U) any_nz = any_nz || !val2.is_zero();
            if constexpr (Deg >= 3U) any_nz = any_nz || !val3.is_zero();
            if (any_nz) {
                const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
                if (!val0.is_zero()) dev_accum_smem_ext_slot(s_acc, 0U, tid, w * val0);
                if (!val1.is_zero()) dev_accum_smem_ext_slot(s_acc, 1U, tid, w * val1);
                if constexpr (Deg >= 2U) {
                    if (!val2.is_zero()) dev_accum_smem_ext_slot(s_acc, 2U, tid, w * val2);
                }
                if constexpr (Deg >= 3U) {
                    if (!val3.is_zero()) dev_accum_smem_ext_slot(s_acc, 3U, tid, w * val3);
                }
            }
        } else {
            if (!val0.is_zero()) dev_accum_smem_ext_slot(s_acc, 0U, tid, val0);
            if (!val1.is_zero()) dev_accum_smem_ext_slot(s_acc, 1U, tid, val1);
            if constexpr (Deg >= 2U) {
                if (!val2.is_zero()) dev_accum_smem_ext_slot(s_acc, 2U, tid, val2);
            }
            if constexpr (Deg >= 3U) {
                if (!val3.is_zero()) dev_accum_smem_ext_slot(s_acc, 3U, tid, val3);
            }
        }
    }

#pragma unroll
    for (uint32_t k = 0U; k <= Deg; ++k) {
        const uint32_t base = (k * 3U) << 8U;
        ExtField ak(Fp::from_raw_unchecked(s_acc[base + (0U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_acc[base + (1U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_acc[base + (2U << 8U) + tid]));
        ak = dev_warp_reduce_ext(ak);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, ak);
        }
        __syncthreads();
        if (warp == 0U) {
            ExtField bk = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            bk = dev_warp_reduce_ext(bk);
            if (lane == 0U) {
                block_out[4 * blockIdx.x + k] = bk;
            }
        }
        __syncthreads();
    }
    if (tid == 0U) {
        if constexpr (Deg < 2U) block_out[4 * blockIdx.x + 2] = ExtField::zero();
        if constexpr (Deg < 3U) block_out[4 * blockIdx.x + 3] = ExtField::zero();
    }
}

// Statically analyze `prog` for pure-Fp or Horner-batched pure-Fp execution, plus exact max Fp stack depth.
// 100% sound: verifies exact abstract stack/tmp types on every instruction before enabling fast path!
void compile_fp_rpn_variants(std::span<const GpuPolyInst> prog,
                             bool& is_pure_fp_out,
                             bool& is_horner_fp_out,
                             uint32_t& max_fp_sp_out,
                             std::vector<GpuPolyInstFp>& fp_prog_out,
                             std::vector<ExtField>& horner_weights_out) {
    is_pure_fp_out = false;
    is_horner_fp_out = false;
    max_fp_sp_out = 8U;
    fp_prog_out.clear();
    horner_weights_out.clear();

    bool pure = true;
    for (const auto& inst : prog) {
        if (inst.op == GpuPolyOp::CONST_EXT || inst.op == GpuPolyOp::HORNER_STEP) {
            pure = false;
            break;
        }
    }
    if (pure) {
        int sp = 0;
        uint32_t max_sp = 0U;
        uint32_t tmp_written = 0U;
        fp_prog_out.reserve(prog.size());
        auto fail_pure = [&]() -> void {
            is_pure_fp_out = false;
            max_fp_sp_out = 8U;
            fp_prog_out.clear();
        };
        for (const auto& inst : prog) {
            switch (inst.op) {
                case GpuPolyOp::LOAD_PRIV:
                case GpuPolyOp::LOAD_PUB:
                case GpuPolyOp::CONST_FP:
                    if (sp >= 8) { fail_pure(); return; }
                    ++sp;
                    break;
                case GpuPolyOp::ADD:
                case GpuPolyOp::SUB:
                case GpuPolyOp::MUL:
                    if (sp < 2) { fail_pure(); return; }
                    --sp;
                    break;
                case GpuPolyOp::NEG:
                case GpuPolyOp::SQUARE:
                case GpuPolyOp::ONE_MINUS:
                case GpuPolyOp::SCALE_FP:
                case GpuPolyOp::ADD_FP:
                    if (sp < 1) { fail_pure(); return; }
                    break;
                case GpuPolyOp::DUP:
                    if (sp < 1 || sp >= 8) { fail_pure(); return; }
                    ++sp;
                    break;
                case GpuPolyOp::SWAP:
                    if (sp < 2) { fail_pure(); return; }
                    break;
                case GpuPolyOp::STORE_TMP:
                    if (sp < 1 || inst.arg >= 4U) { fail_pure(); return; }
                    --sp;
                    tmp_written |= (1U << inst.arg);
                    break;
                case GpuPolyOp::LOAD_TMP:
                    if (inst.arg >= 4U || ((tmp_written & (1U << inst.arg)) == 0U) || sp >= 8) {
                        fail_pure();
                        return;
                    }
                    ++sp;
                    break;
                default:
                    fail_pure();
                    return;
            }
            max_sp = std::max(max_sp, static_cast<uint32_t>(sp));
            fp_prog_out.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
        }
        if (sp != 1) {
            fail_pure();
            return;
        }
        max_fp_sp_out = max_sp;
        is_pure_fp_out = true;
        return;
    }

    enum class AbsT : uint8_t { UNDEF = 0, FP = 1, ACC = 2 };
    std::array<AbsT, 16> stk{};
    std::array<AbsT, 4> tmp{};
    tmp.fill(AbsT::UNDEF);
    int sp = 0;
    uint32_t max_sp = 0U;
    bool has_acc = false;
    std::vector<ExtField> etas;
    std::vector<GpuPolyInstFp> cand;
    cand.reserve(prog.size());

    auto fail = [&]() -> void {
        is_horner_fp_out = false;
        max_fp_sp_out = 8U;
        fp_prog_out.clear();
        horner_weights_out.clear();
    };

    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
            case GpuPolyOp::LOAD_PUB:
            case GpuPolyOp::CONST_FP:
                if (sp >= 8 + (has_acc ? 1 : 0)) { fail(); return; }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::CONST_EXT:
                fail();
                return;
            case GpuPolyOp::ADD:
            case GpuPolyOp::SUB:
            case GpuPolyOp::MUL:
                if (sp < 2 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP ||
                    stk[static_cast<size_t>(sp - 2)] != AbsT::FP) {
                    fail();
                    return;
                }
                --sp;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::NEG:
            case GpuPolyOp::SQUARE:
            case GpuPolyOp::ONE_MINUS:
            case GpuPolyOp::SCALE_FP:
            case GpuPolyOp::ADD_FP:
                if (sp < 1 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) { fail(); return; }
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::DUP:
                if (sp < 1 || sp >= 8 + (has_acc ? 1 : 0) || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) {
                    fail();
                    return;
                }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::SWAP:
                if (sp < 2 || stk[static_cast<size_t>(sp - 1)] != AbsT::FP ||
                    stk[static_cast<size_t>(sp - 2)] != AbsT::FP) {
                    fail();
                    return;
                }
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::STORE_TMP:
                if (sp < 1 || inst.arg >= 4U || stk[static_cast<size_t>(sp - 1)] != AbsT::FP) {
                    fail();
                    return;
                }
                --sp;
                tmp[inst.arg] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::LOAD_TMP:
                if (inst.arg >= 4U || tmp[inst.arg] != AbsT::FP || sp >= 8 + (has_acc ? 1 : 0)) {
                    fail();
                    return;
                }
                stk[static_cast<size_t>(sp++)] = AbsT::FP;
                cand.push_back(GpuPolyInstFp{static_cast<uint8_t>(inst.op), inst.arg, inst.imm.c0});
                break;
            case GpuPolyOp::HORNER_STEP: {
                if (sp != 2 || stk[1] != AbsT::FP) { fail(); return; }
                if (!has_acc) {
                    if (stk[0] != AbsT::FP) { fail(); return; }
                    has_acc = true;
                    stk[0] = AbsT::ACC;
                    sp = 1;
                    etas.push_back(inst.imm);
                    cand.push_back(GpuPolyInstFp{kOpHornerEmitFirstPair, 0U, Fp::zero()});
                } else {
                    if (stk[0] != AbsT::ACC) { fail(); return; }
                    sp = 1;
                    const uint32_t rel_idx = static_cast<uint32_t>(etas.size()) + 1U;
                    if (rel_idx >= kMaxHornerRels) { fail(); return; }
                    etas.push_back(inst.imm);
                    cand.push_back(GpuPolyInstFp{kOpHornerEmitRel, rel_idx, Fp::zero()});
                }
                break;
            }
        }
        const int fp_depth = sp - (has_acc ? 1 : 0);
        if (fp_depth > 0) {
            max_sp = std::max(max_sp, static_cast<uint32_t>(fp_depth));
        }
    }

    if (!has_acc || sp != 1 || stk[0] != AbsT::ACC || etas.empty() || etas.size() + 1U > kMaxHornerRels) {
        fail();
        return;
    }

    const size_t H = etas.size();
    horner_weights_out.resize(H + 1U);
    horner_weights_out[H] = ExtField::one();
    for (int m = static_cast<int>(H) - 1; m >= 0; --m) {
        horner_weights_out[static_cast<size_t>(m)] =
            horner_weights_out[static_cast<size_t>(m + 1)] * etas[static_cast<size_t>(m)];
    }
    max_fp_sp_out = max_sp;
    fp_prog_out = std::move(cand);
    is_horner_fp_out = true;
}

// ============================================================================
// GPU LogUp-GKR Leaf Materialization + Fused Rebuilt/Bottom-Layer Kernels (V2)
// ============================================================================

struct GpuLogUpColDev {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const uint8_t* u8_ptr = nullptr;
    const uint16_t* u16_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    const ExtField* kron_lo_ptr = nullptr;
    const ExtField* kron_hi_ptr = nullptr;
    uint64_t kron_lo_mask = 0ULL;
    uint32_t kron_m_lo = 0U;
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    Fp pair_scale = Fp::zero();
    Fp pair_shift = Fp::zero();
    ExtField pair_ext_scale0 = ExtField::zero();
    ExtField pair_ext_scale1 = ExtField::zero();
    uint64_t half_mask = 0ULL;     // Always 1ULL << (ell - 1U) for MSB-pair selection!
    uint64_t valid_len = ~0ULL;    // Jagged resident slice length (< logical_sub_sz => implicit zero padding!)
    size_t strip_take = 0ULL;      // For is_strip_contig == 2U: half_stripes * take
    uint8_t is_fp = 1U;
    uint8_t is_strip_contig = 0U;  // 0=resident/cached, 1=full-streamed(num_stripes*take), 2=half-streamed(half_stripes*take)
    uint8_t has_msb_pair = 0U;     // 0=none, 1=Fp pair, 2=Ext pair
    uint8_t col_mode = 0U;         // 0=table, 1=Kronecker eq_lo*eq_hi, 2=physical_index
    uint8_t compact_mode = 0U;     // 0=raw fp, 1=u8, 2=u8_4k (val << 12), 3=u16
};

__device__ __forceinline__ Fp dev_load_logup_raw_fp(const GpuLogUpColDev& c, uint64_t idx) {
    if (idx >= c.valid_len) return Fp::zero();
    if (c.compact_mode == 0U) return c.fp_ptr[idx];
    if (c.compact_mode == 1U) return Fp::from_raw_unchecked(static_cast<uint64_t>(c.u8_ptr[idx]));
    if (c.compact_mode == 2U) return Fp::from_raw_unchecked(static_cast<uint64_t>(c.u8_ptr[idx]) << 12U);
    return Fp::from_raw_unchecked(static_cast<uint64_t>(c.u16_ptr[idx]));
}

__device__ __forceinline__ ExtField dev_eval_logup_col(const GpuLogUpColDev& c,
                                                       uint64_t row_idx,
                                                       size_t strip_pos) {
    if (c.col_mode == 1U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        ExtField v = c.kron_lo_ptr[idx & c.kron_lo_mask] * c.kron_hi_ptr[idx >> c.kron_m_lo];
        if (c.has_msb_pair == 2U) {
            const bool hi = ((row_idx & c.half_mask) != 0ULL);
            v = v * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0);
        }
        return v + ExtField(c.shift);
    }
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        return ExtField(Fp::from_raw_unchecked(idx) * c.scale + c.shift);
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    if (c.is_fp != 0U) {
        const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
        const Fp sc = hi ? c.pair_scale : c.scale;
        const Fp sh = hi ? c.pair_shift : c.shift;
        const Fp raw = dev_load_logup_raw_fp(c, idx);
        return ExtField(raw * sc + sh);
    }
    const ExtField raw_e = (idx < c.valid_len) ? c.ext_ptr[idx] : ExtField::zero();
    if (c.has_msb_pair == 2U) {
        const bool hi = ((row_idx & c.half_mask) != 0ULL);
        return raw_e * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0) + ExtField(c.shift);
    }
    return raw_e * c.scale + ExtField(c.shift);
}

__device__ __forceinline__ Fp dev_eval_logup_col_fp(const GpuLogUpColDev& c,
                                                    uint64_t row_idx,
                                                    size_t strip_pos) {
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        const Fp raw = Fp::from_raw_unchecked(idx);
        return (c.scale == Fp::one() ? raw : raw * c.scale) + c.shift;
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
    const Fp sc = hi ? c.pair_scale : c.scale;
    const Fp sh = hi ? c.pair_shift : c.shift;
    const Fp raw = dev_load_logup_raw_fp(c, idx);
    return (sc == Fp::one() ? raw : raw * sc) + sh;
}

struct UnitFpGammaPowers {
    ExtField g1;
    ExtField g2;
    ExtField g3;
    ExtField g4;
    ExtField two_g1;
    ExtField four_g3;
};

inline UnitFpGammaPowers make_unit_fp_gamma_powers(ExtField gamma) noexcept {
    const ExtField g2 = gamma * gamma;
    const ExtField g3 = g2 * gamma;
    const ExtField g4 = g2 * g2;
    const ExtField two_g1 = gamma + gamma;
    const ExtField two_g3 = g3 + g3;
    const ExtField four_g3 = two_g3 + two_g3;
    return UnitFpGammaPowers{gamma, g2, g3, g4, two_g1, four_g3};
}

// Exact 4-leaf unit-numerator Fp reduction via monic Fp polynomial f(X) = prod (X - v_i):
//   q = f(gamma), p = f'(gamma). ZERO ExtField*ExtField muls, ZERO local arrays!
__device__ __forceinline__ void dev_reduce_4_unit_fp(Fp v0,
                                                     Fp v1,
                                                     Fp v2,
                                                     Fp v3,
                                                     const UnitFpGammaPowers& gp,
                                                     ExtField& p_out,
                                                     ExtField& q_out) {
    const Fp a1 = -(v0 + v1);
    const Fp a0 = v0 * v1;
    const Fp b1 = -(v2 + v3);
    const Fp b0 = v2 * v3;

    const Fp c3 = a1 + b1;
    const Fp c2 = a0 + b0 + a1 * b1;
    const Fp c1 = a0 * b1 + a1 * b0;
    const Fp c0 = a0 * b0;

    ExtField q = gp.g4 + gp.g3 * c3 + gp.g2 * c2 + gp.g1 * c1;
    q.c0 += c0;

    const Fp three_c3 = c3 + c3 + c3;
    const Fp two_c2 = c2 + c2;
    ExtField p = gp.four_g3 + gp.g2 * three_c3 + gp.g1 * two_c2;
    p.c0 += c1;

    p_out = p;
    q_out = q;
}

template <bool UnitFp>
constexpr unsigned kLogUpTileNodes = UnitFp ? 32U : 16U;

// Threads load contiguous nodes within each stripe. Shared-memory reductions
// eliminate the high row bits in the same order as logup_gkr_reduce_layer_kernel.
template <bool UnitFp>
__global__ __launch_bounds__(256) void logup_gkr_leaf_reduce_streamed_kernel(
    const GpuLogUpColDev* __restrict__ val_cols,
    uint32_t d_col,
    const ExtField* __restrict__ alphas,
    const __grid_constant__ GpuLogUpColDev col,
    bool p_is_const_one,
    bool negate_p,
    uint32_t reduce_depth,
    uint64_t stripe_stride,
    uint64_t strip_off,
    size_t strip_take,
    const __grid_constant__ UnitFpGammaPowers gp,
    uint8_t gamma_is_base,
    ExtField* __restrict__ p_out,
    ExtField* __restrict__ q_out,
    uint32_t* __restrict__ d_pole) {
    constexpr unsigned kTile = kLogUpTileNodes<UnitFp>;
    constexpr unsigned kMaxStripes = UnitFp ? 8U : 32U;
    __shared__ uint64_t s_p[3U * kTile * kMaxStripes];
    __shared__ uint64_t s_q[3U * kTile * kMaxStripes];

    const unsigned tid = threadIdx.x;
    const size_t t = static_cast<size_t>(blockIdx.x) * kTile + tid % kTile;
    const uint64_t base_row = strip_off + t;
    const unsigned stripes = 1U << (UnitFp ? reduce_depth - 2U : reduce_depth);
    const unsigned entries = stripes * kTile;
    if (t < strip_take) {
#pragma unroll 1
        for (unsigned i = tid; i < entries; i += blockDim.x) {
            const unsigned j = i / kTile;
            if constexpr (UnitFp) {
                const Fp v0 = dev_eval_logup_col_fp(col, base_row + j * stripe_stride, j * strip_take + t);
                const Fp v1 = dev_eval_logup_col_fp(
                    col, base_row + (j + 2U * stripes) * stripe_stride, (j + 2U * stripes) * strip_take + t);
                const Fp v2 = dev_eval_logup_col_fp(
                    col, base_row + (j + stripes) * stripe_stride, (j + stripes) * strip_take + t);
                const Fp v3 = dev_eval_logup_col_fp(
                    col, base_row + (j + 3U * stripes) * stripe_stride, (j + 3U * stripes) * strip_take + t);
                if (gamma_is_base != 0U &&
                    (gp.g1.c0 == v0 || gp.g1.c0 == v1 || gp.g1.c0 == v2 || gp.g1.c0 == v3)) {
                    atomicOr(d_pole, 1U);
                }
                ExtField p, q;
                dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, p, q);
                dev_store_smem_ext(s_p, i, p);
                dev_store_smem_ext(s_q, i, q);
            } else {
                const uint64_t row = base_row + j * stripe_stride;
                const size_t pos = j * strip_take + t;
                {
                    ExtField value = dev_eval_logup_col(val_cols[0], row, pos);
                    for (uint32_t c = 1U; c < d_col; ++c) {
                        value += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, pos);
                    }
                    const ExtField q = gp.g1 - value;
                    if (q.is_zero()) atomicOr(d_pole, 1U);
                    dev_store_smem_ext(s_q, i, q);
                }
                const ExtField p = p_is_const_one ? ExtField::one() : dev_eval_logup_col(col, row, pos);
                dev_store_smem_ext(s_p, i, negate_p ? -p : p);
            }
        }
    }
    __syncthreads();

    for (unsigned half = entries >> 1U; half >= kTile; half >>= 1U) {
        if (t < strip_take) {
#pragma unroll 1
            for (unsigned i = tid; i < half; i += blockDim.x) {
                const ExtField q0 = dev_load_smem_ext(s_q, i);
                const ExtField q1 = dev_load_smem_ext(s_q, i + half);
                const ExtField p = dev_load_smem_ext(s_p, i) * q1 + dev_load_smem_ext(s_p, i + half) * q0;
                const ExtField q = q0 * q1;
                if (half == kTile) {
                    p_out[t] = p;
                    q_out[t] = q;
                } else {
                    dev_store_smem_ext(s_p, i, p);
                    dev_store_smem_ext(s_q, i, q);
                }
            }
        }
        if (half > kTile) __syncthreads();
    }
}

// Multi-leaf build kernel for rebuilt >= 1 (reduce_depth >= 2 -> 4, 8, 16, 32 leaves/thread) on unit_fp.
__global__ __launch_bounds__(256) void logup_gkr_leaf_reduce_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint32_t reduce_depth,
    uint64_t stride_elems,
    uint64_t strip_off,
    size_t strip_take,
    const __grid_constant__ UnitFpGammaPowers gp,
    uint8_t gamma_is_base,
    ExtField* __restrict__ p_out,
    ExtField* __restrict__ q_out,
    uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t num_quads = 1U << (reduce_depth - 2U);

    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t base_row = strip_off + static_cast<uint64_t>(t);
        ExtField acc_p = ExtField::zero();
        ExtField acc_q = ExtField::one();

#pragma unroll 1
        for (uint32_t qi = 0U; qi < num_quads; ++qi) {
            const uint32_t j0 = 4U * qi;
            const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 0U) * stride_elems,
                                                static_cast<size_t>(j0 + 0U) * strip_take + t);
            const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 1U) * stride_elems,
                                                static_cast<size_t>(j0 + 1U) * strip_take + t);
            const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 2U) * stride_elems,
                                                static_cast<size_t>(j0 + 2U) * strip_take + t);
            const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(j0 + 3U) * stride_elems,
                                                static_cast<size_t>(j0 + 3U) * strip_take + t);
            if (gamma_is_base != 0U &&
                (gp.g1.c0 == v0 || gp.g1.c0 == v1 || gp.g1.c0 == v2 || gp.g1.c0 == v3)) {
                atomicOr(d_pole, 1U);
            }
            ExtField qp, qq;
            dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
            if (qi == 0U) {
                acc_p = qp;
                acc_q = qq;
            } else {
                const ExtField np = acc_p * qq + qp * acc_q;
                acc_q = acc_q * qq;
                acc_p = np;
            }
        }
        p_out[t] = acc_p;
        q_out[t] = acc_q;
    }
}

// Multi-leaf build kernel for rebuilt >= 1 (reduce_depth >= 2) on general segments.
__global__ __launch_bounds__(256) void logup_gkr_leaf_reduce_multi_general_kernel(
    const GpuLogUpColDev* __restrict__ val_cols,
    uint32_t d_col,
    const ExtField* __restrict__ alphas,
    GpuLogUpColDev p_col,
    uint8_t p_is_const_one,
    uint8_t negate_p,
    uint32_t reduce_depth,
    uint64_t stride_elems,
    uint64_t strip_off,
    size_t strip_take,
    ExtField gamma,
    ExtField* __restrict__ p_out,
    ExtField* __restrict__ q_out,
    uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t num_leaves = 1U << reduce_depth;

    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t base_row = strip_off + static_cast<uint64_t>(t);
        ExtField acc_p = ExtField::zero();
        ExtField acc_q = ExtField::one();

#pragma unroll 1
        for (uint32_t j = 0U; j < num_leaves; ++j) {
            const uint64_t row = base_row + static_cast<uint64_t>(j) * stride_elems;
            const size_t spos = static_cast<size_t>(j) * strip_take + t;
            ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
            for (uint32_t c = 1U; c < d_col; ++c) {
                val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
            }
            const ExtField qj = gamma - val;
            if (qj.is_zero()) {
                atomicOr(d_pole, 1U);
            }
            ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
            if (negate_p != 0U) {
                pj = -pj;
            }
            if (j == 0U) {
                acc_p = pj;
                acc_q = qj;
            } else {
                const ExtField np = acc_p * qj + pj * acc_q;
                acc_q = acc_q * qj;
                acc_p = np;
            }
        }
        p_out[t] = acc_p;
        q_out[t] = acc_q;
    }
}

// Fast unit-Fp Q-only strip materializer for k == ell - 1 when S >= 2 (multi-round streamed bottom layer).
__global__ __launch_bounds__(256) void logup_gkr_leaf_strip_q_only_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half,
    uint64_t elem_off,
    size_t elem_take,
    ExtField gamma,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i0 + half, elem_take + t);
        ExtField q0 = gamma;
        q0.c0 -= v0;
        ExtField q1 = gamma;
        q1.c0 -= v1;
        q0_out[t] = q0;
        q1_out[t] = q1;
    }
}

// Phase-B rebuilt-layer strip materializer (leaf_depth >= 1) on unit_fp:
// Even stripes 2*j -> (p0, q0), odd stripes 2*j+1 -> (p1, q1), stride = half_k = 2^k.
__global__ __launch_bounds__(256) void logup_gkr_layer_strip_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint32_t leaf_depth,
    uint64_t half_k,
    uint64_t elem_off,
    size_t elem_take,
    UnitFpGammaPowers gp,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t base_row = elem_off + static_cast<uint64_t>(t);
        if (leaf_depth == 1U) {
            {
                const Fp v0 = dev_eval_logup_col_fp(col0, base_row, t);
                const Fp v1 = dev_eval_logup_col_fp(col0, base_row + 2ULL * half_k, 2ULL * elem_take + t);
                const Fp s = v0 + v1;
                const Fp pr = v0 * v1;
                ExtField po = gp.two_g1;
                po.c0 -= s;
                ExtField qo = gp.g2 - gp.g1 * s;
                qo.c0 += pr;
                p0_out[t] = po;
                q0_out[t] = qo;
            }
            {
                const Fp v0 = dev_eval_logup_col_fp(col0, base_row + half_k, elem_take + t);
                const Fp v1 = dev_eval_logup_col_fp(col0, base_row + 3ULL * half_k, 3ULL * elem_take + t);
                const Fp s = v0 + v1;
                const Fp pr = v0 * v1;
                ExtField po = gp.two_g1;
                po.c0 -= s;
                ExtField qo = gp.g2 - gp.g1 * s;
                qo.c0 += pr;
                p1_out[t] = po;
                q1_out[t] = qo;
            }
        } else {
            const uint32_t num_quads = 1U << (leaf_depth - 2U);
            {
                ExtField acc_p = ExtField::zero();
                ExtField acc_q = ExtField::one();
#pragma unroll 1
                for (uint32_t qi = 0U; qi < num_quads; ++qi) {
                    const uint32_t s0 = 8U * qi;
                    const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 0U) * half_k,
                                                        static_cast<size_t>(s0 + 0U) * elem_take + t);
                    const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 2U) * half_k,
                                                        static_cast<size_t>(s0 + 2U) * elem_take + t);
                    const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 4U) * half_k,
                                                        static_cast<size_t>(s0 + 4U) * elem_take + t);
                    const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 6U) * half_k,
                                                        static_cast<size_t>(s0 + 6U) * elem_take + t);
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
                    if (qi == 0U) {
                        acc_p = qp;
                        acc_q = qq;
                    } else {
                        const ExtField np = acc_p * qq + qp * acc_q;
                        acc_q = acc_q * qq;
                        acc_p = np;
                    }
                }
                p0_out[t] = acc_p;
                q0_out[t] = acc_q;
            }
            {
                ExtField acc_p = ExtField::zero();
                ExtField acc_q = ExtField::one();
#pragma unroll 1
                for (uint32_t qi = 0U; qi < num_quads; ++qi) {
                    const uint32_t s0 = 8U * qi + 1U;
                    const Fp v0 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 0U) * half_k,
                                                        static_cast<size_t>(s0 + 0U) * elem_take + t);
                    const Fp v1 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 2U) * half_k,
                                                        static_cast<size_t>(s0 + 2U) * elem_take + t);
                    const Fp v2 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 4U) * half_k,
                                                        static_cast<size_t>(s0 + 4U) * elem_take + t);
                    const Fp v3 = dev_eval_logup_col_fp(col0, base_row + static_cast<uint64_t>(s0 + 6U) * half_k,
                                                        static_cast<size_t>(s0 + 6U) * elem_take + t);
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, qp, qq);
                    if (qi == 0U) {
                        acc_p = qp;
                        acc_q = qq;
                    } else {
                        const ExtField np = acc_p * qq + qp * acc_q;
                        acc_q = acc_q * qq;
                        acc_p = np;
                    }
                }
                p1_out[t] = acc_p;
                q1_out[t] = acc_q;
            }
        }
    }
}

// Phase-B rebuilt-layer strip materializer (leaf_depth >= 1) on general segments.
__global__ __launch_bounds__(256) void logup_gkr_layer_strip_general_kernel(
    const GpuLogUpColDev* __restrict__ val_cols,
    uint32_t d_col,
    const ExtField* __restrict__ alphas,
    GpuLogUpColDev p_col,
    uint8_t p_is_const_one,
    uint8_t negate_p,
    uint32_t leaf_depth,
    uint64_t half_k,
    uint64_t elem_off,
    size_t elem_take,
    ExtField gamma,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t leaves_per_child = 1U << leaf_depth;

    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t base_row = elem_off + static_cast<uint64_t>(t);
        {
            ExtField acc_p = ExtField::zero();
            ExtField acc_q = ExtField::one();
#pragma unroll 1
            for (uint32_t j = 0U; j < leaves_per_child; ++j) {
                const uint32_t s = 2U * j;
                const uint64_t row = base_row + static_cast<uint64_t>(s) * half_k;
                const size_t spos = static_cast<size_t>(s) * elem_take + t;
                ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
                for (uint32_t c = 1U; c < d_col; ++c) {
                    val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
                }
                const ExtField qj = gamma - val;
                ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
                if (negate_p != 0U) pj = -pj;
                if (j == 0U) {
                    acc_p = pj;
                    acc_q = qj;
                } else {
                    const ExtField np = acc_p * qj + pj * acc_q;
                    acc_q = acc_q * qj;
                    acc_p = np;
                }
            }
            p0_out[t] = acc_p;
            q0_out[t] = acc_q;
        }
        {
            ExtField acc_p = ExtField::zero();
            ExtField acc_q = ExtField::one();
#pragma unroll 1
            for (uint32_t j = 0U; j < leaves_per_child; ++j) {
                const uint32_t s = 2U * j + 1U;
                const uint64_t row = base_row + static_cast<uint64_t>(s) * half_k;
                const size_t spos = static_cast<size_t>(s) * elem_take + t;
                ExtField val = dev_eval_logup_col(val_cols[0], row, spos);
                for (uint32_t c = 1U; c < d_col; ++c) {
                    val += alphas[c - 1U] * dev_eval_logup_col(val_cols[c], row, spos);
                }
                const ExtField qj = gamma - val;
                ExtField pj = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, row, spos);
                if (negate_p != 0U) pj = -pj;
                if (j == 0U) {
                    acc_p = pj;
                    acc_q = qj;
                } else {
                    const ExtField np = acc_p * qj + pj * acc_q;
                    acc_q = acc_q * qj;
                    acc_p = np;
                }
            }
            p1_out[t] = acc_p;
            q1_out[t] = acc_q;
        }
    }
}

// Fast unit-numerator Fp leaf + Layer-(ell-1) fused reduction kernel (zero ExtField*ExtField muls!):
__global__ void logup_gkr_leaf_reduce_unit_fp_kernel(GpuLogUpColDev col0,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField two_gamma,
                                                     ExtField gamma2,
                                                     uint8_t gamma_is_base,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i1, strip_take + t);
        if (gamma_is_base != 0U && (gamma.c0 == v0 || gamma.c0 == v1)) {
            atomicOr(d_pole, 1U);
        }
        const Fp s = v0 + v1;
        const Fp pr = v0 * v1;
        ExtField po = two_gamma;
        po.c0 -= s;
        ExtField qo = gamma2 - gamma * s;
        qo.c0 += pr;
        p_out[t] = po;
        q_out[t] = qo;
    }
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Evaluator directly from Fp (ZERO strip allocs/writes!):
//   F(gamma - u, gamma - w) = C0 - C1*(u + w) + C2*(u * w)
//   Uses exact linear identity (u2 + w2) = 2*(u1 + w1) - (u0 + w0) so acc_s2 = 2*acc_s1 - acc_s0!
__global__ __launch_bounds__(256) void logup_gkr_bottom_r0_eval_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_elems,
    uint64_t elem_off,
    size_t strip_pairs,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    ExtField c0,
    ExtField c1,
    ExtField c2,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_c[3 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    if (tid == 0U) {
        dev_store_smem_ext(s_c, 0U, c0);
        dev_store_smem_ext(s_c, 1U, c1);
        dev_store_smem_ext(s_c, 2U, c2);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * strip_pairs;

    ExtField acc_w = ExtField::zero();
    ExtField acc_s0 = ExtField::zero();
    ExtField acc_p0 = ExtField::zero();
    ExtField acc_s1 = ExtField::zero();
    ExtField acc_p1 = ExtField::zero();
    ExtField acc_p2 = ExtField::zero();

    for (size_t t = gid; t < strip_pairs; t += stride) {
        const ExtField w = eq_lo[t & lo_mask] * eq_hi[t >> log2_n_lo];
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;
        const uint64_t r0 = elem_off + static_cast<uint64_t>(sp0);
        const uint64_t r1 = r0 + 1ULL;

        const Fp u0 = dev_eval_logup_col_fp(col0, r0, sp0);
        const Fp u1 = dev_eval_logup_col_fp(col0, r1, sp1);
        const Fp w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
        const Fp w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);
        const Fp u2 = (u1 + u1) - u0;
        const Fp w2 = (w1 + w1) - w0;

        acc_w += w;
        acc_s0 += w * (u0 + w0);
        acc_p0 += w * (u0 * w0);
        acc_s1 += w * (u1 + w1);
        acc_p1 += w * (u1 * w1);
        acc_p2 += w * (u2 * w2);
    }

    acc_w = dev_warp_reduce_ext(acc_w);
    acc_s0 = dev_warp_reduce_ext(acc_s0);
    acc_p0 = dev_warp_reduce_ext(acc_p0);
    acc_s1 = dev_warp_reduce_ext(acc_s1);
    acc_p1 = dev_warp_reduce_ext(acc_p1);
    acc_p2 = dev_warp_reduce_ext(acc_p2);

    if (lane == 0U) {
        const ExtField sc0 = dev_load_smem_ext(s_c, 0U);
        const ExtField sc1 = dev_load_smem_ext(s_c, 1U);
        const ExtField sc2 = dev_load_smem_ext(s_c, 2U);
        const ExtField acc_s2_w = (acc_s1 + acc_s1) - acc_s0;
        const ExtField base_w = sc0 * acc_w;
        const ExtField f0 = base_w - sc1 * acc_s0 + sc2 * acc_p0;
        const ExtField f1 = base_w - sc1 * acc_s1 + sc2 * acc_p1;
        const ExtField f2 = base_w - sc1 * acc_s2_w + sc2 * acc_p2;
        dev_store_smem_ext(s_f0, warp, f0);
        dev_store_smem_ext(s_f1, warp, f1);
        dev_store_smem_ext(s_f2, warp, f2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Fold directly from Fp (0 Ext*Ext, writes ONLY q0, q1!):
__global__ void logup_gkr_bottom_r0_fold_unit_fp_kernel(GpuLogUpColDev col0,
                                                        uint64_t half_elems,
                                                        uint64_t elem_off,
                                                        size_t strip_pairs,
                                                        ExtField gamma,
                                                        ExtField gamma_r,
                                                        ExtField* __restrict__ q0_out,
                                                        ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * strip_pairs;
    for (size_t t = gid; t < strip_pairs; t += stride) {
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;
        const uint64_t r0 = elem_off + static_cast<uint64_t>(sp0);
        const uint64_t r1 = r0 + 1ULL;

        const Fp u0 = dev_eval_logup_col_fp(col0, r0, sp0);
        const Fp u1 = dev_eval_logup_col_fp(col0, r1, sp1);
        const Fp w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
        const Fp w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);

        ExtField o0 = gamma + gamma_r * (u0 - u1);
        o0.c0 -= u0;
        ExtField o1 = gamma + gamma_r * (w0 - w1);
        o1.c0 -= w0;
        q0_out[t] = o0;
        q1_out[t] = o1;
    }
}

// FUSED Bottom-Layer (k == ell - 1) Multi-Round (r >= 1) Evaluator directly from Fp (ZERO d_strip writes, 0 B spills!).
// Exploits sum_j eq(gammas; j) == 1 => sum_j w_j*(gamma - v_j) == gamma - sum_j w_j*v_j (only ExtField*Fp in inner loop!).
__global__ __launch_bounds__(256) void logup_gkr_bottom_fold_eval_multi_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half_elems,
    size_t half,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    ExtField gamma,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_gl[2 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_gl, 0U, gamma);
        dev_store_smem_ext(s_gl, 1U, lambda_k);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
        const uint64_t base1 = base0 + static_cast<uint64_t>(m);

        ExtField s00 = ExtField::zero();
        ExtField s01 = ExtField::zero();
        ExtField s10 = ExtField::zero();
        ExtField s11 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const Fp u0 = dev_eval_logup_col_fp(col0, base0 + j, 0ULL);
            const Fp u1 = dev_eval_logup_col_fp(col0, base1 + j, 0ULL);
            const Fp w0 = dev_eval_logup_col_fp(col0, base0 + half_elems + j, 0ULL);
            const Fp w1 = dev_eval_logup_col_fp(col0, base1 + half_elems + j, 0ULL);
            if (u0.v != 0ULL) s00 += ew * u0;
            if (u1.v != 0ULL) s01 += ew * u1;
            if (w0.v != 0ULL) s10 += ew * w0;
            if (w1.v != 0ULL) s11 += ew * w1;
        }

        const ExtField sg = dev_load_smem_ext(s_gl, 0U);
        const ExtField slam = dev_load_smem_ext(s_gl, 1U);
        const ExtField q0_0 = sg - s00;
        const ExtField q0_1 = sg - s01;
        const ExtField q1_0 = sg - s10;
        const ExtField q1_1 = sg - s11;

        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        ExtField t0 = slam * q0_0;
        t0.c0 += Fp::one();
        ExtField t1 = slam * q0_1;
        t1.c0 += Fp::one();

        acc0 += w * (q0_0 + t0 * q1_0);
        acc1 += w * (q0_1 + t1 * q1_1);

        const ExtField t2 = (t1 + t1) - t0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        acc2 += w * (q0_2 + t2 * q1_2);
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// FUSED Bottom-Layer (k == ell - 1) Multi-Round Fold (S >= 2) directly from Fp (ZERO d_strip writes, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_bottom_fold_multi_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half_elems,
    size_t out_len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField gamma,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const unsigned tid = threadIdx.x;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < out_len; t += stride) {
        const uint64_t base = static_cast<uint64_t>(t) << fold_bits;
        ExtField s0 = ExtField::zero();
        ExtField s1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const Fp u = dev_eval_logup_col_fp(col0, base + j, 0ULL);
            const Fp w = dev_eval_logup_col_fp(col0, base + half_elems + j, 0ULL);
            if (u.v != 0ULL) s0 += ew * u;
            if (w.v != 0ULL) s1 += ew * w;
        }
        q0_out[t] = gamma - s0;
        q1_out[t] = gamma - s1;
    }
}

// FUSED Depth-1 (k == ell - 2, leaf_depth == 1) Round 0 Evaluator directly from Fp (ZERO d_strip writes, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_d1_eval_r0_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    size_t half,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_gp[4 * 3];
    __shared__ uint64_t s_acc[3U * 3U * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    if (tid == 0U) {
        dev_store_smem_ext(s_gp, 0U, gp.g1);
        dev_store_smem_ext(s_gp, 1U, gp.g2);
        dev_store_smem_ext(s_gp, 2U, gp.two_g1);
        dev_store_smem_ext(s_gp, 3U, lambda_k);
    }
#pragma unroll
    for (unsigned s = 0U; s < 9U; ++s) {
        s_acc[(s << 8U) + tid] = 0ULL;
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t hk2 = 2ULL * half_k;
    const uint64_t hk3 = 3ULL * half_k;

    for (size_t idx = gid; idx < half; idx += stride) {
        const uint64_t r0 = static_cast<uint64_t>(2ULL * idx);
        const uint64_t r1 = r0 + 1ULL;
        const ExtField g1 = dev_load_smem_ext(s_gp, 0U);
        const ExtField g2 = dev_load_smem_ext(s_gp, 1U);
        const ExtField two_g1 = dev_load_smem_ext(s_gp, 2U);
        const ExtField slam = dev_load_smem_ext(s_gp, 3U);

        ExtField q0_0, t0;
        {
            const Fp a = dev_eval_logup_col_fp(col0, r0, 0ULL);
            const Fp b = dev_eval_logup_col_fp(col0, r0 + hk2, 0ULL);
            const Fp sm = a + b;
            q0_0 = g2 - g1 * sm;
            q0_0.c0 += a * b;
            ExtField p0_0 = two_g1;
            p0_0.c0 -= sm;
            t0 = slam * q0_0 + p0_0;
        }
        ExtField q0_1, t1;
        {
            const Fp a = dev_eval_logup_col_fp(col0, r1, 0ULL);
            const Fp b = dev_eval_logup_col_fp(col0, r1 + hk2, 0ULL);
            const Fp sm = a + b;
            q0_1 = g2 - g1 * sm;
            q0_1.c0 += a * b;
            ExtField p0_1 = two_g1;
            p0_1.c0 -= sm;
            t1 = slam * q0_1 + p0_1;
        }
        Fp s10, s11;
        ExtField q1_0, q1_1;
        {
            const Fp a = dev_eval_logup_col_fp(col0, r0 + half_k, 0ULL);
            const Fp b = dev_eval_logup_col_fp(col0, r0 + hk3, 0ULL);
            s10 = a + b;
            q1_0 = g2 - g1 * s10;
            q1_0.c0 += a * b;
        }
        {
            const Fp a = dev_eval_logup_col_fp(col0, r1 + half_k, 0ULL);
            const Fp b = dev_eval_logup_col_fp(col0, r1 + hk3, 0ULL);
            s11 = a + b;
            q1_1 = g2 - g1 * s11;
            q1_1.c0 += a * b;
        }

        ExtField v0 = t0 * q1_0;
        ExtField v1 = t1 * q1_1;
        ExtField v2 = ((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0);

        ExtField p1_0 = two_g1;
        p1_0.c0 -= s10;
        ExtField p1_1 = two_g1;
        p1_1.c0 -= s11;
        v0 += p1_0 * q0_0;
        v1 += p1_1 * q0_1;
        v2 += ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0);

        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        dev_accum_smem_ext_slot(s_acc, 0U, tid, w * v0);
        dev_accum_smem_ext_slot(s_acc, 1U, tid, w * v1);
        dev_accum_smem_ext_slot(s_acc, 2U, tid, w * v2);
    }

    ExtField acc0(Fp::from_raw_unchecked(s_acc[(0U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(1U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(2U << 8U) + tid]));
    ExtField acc1(Fp::from_raw_unchecked(s_acc[(3U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(4U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(5U << 8U) + tid]));
    ExtField acc2(Fp::from_raw_unchecked(s_acc[(6U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(7U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(8U << 8U) + tid]));
    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// FUSED Depth-1 (k == ell - 2, leaf_depth == 1) Multi-Round (r >= 1) Evaluator directly from Fp (ZERO d_strip writes, 0 B spills!).
// Exploits sum_j w_j == 1 => P_fold = 2*gamma - S_acc, Q_fold = gamma^2 - gamma*S_acc + Pr_acc (only ExtField*Fp in inner loops!).
__global__ __launch_bounds__(256) void logup_gkr_d1_fold_eval_multi_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half_k,
    size_t half,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_gp[4 * 3];
    __shared__ uint64_t s_acc[3U * 3U * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_gp, 0U, gp.g1);
        dev_store_smem_ext(s_gp, 1U, gp.g2);
        dev_store_smem_ext(s_gp, 2U, gp.two_g1);
        dev_store_smem_ext(s_gp, 3U, lambda_k);
    }
#pragma unroll
    for (unsigned s = 0U; s < 9U; ++s) {
        s_acc[(s << 8U) + tid] = 0ULL;
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t hk2 = 2ULL * half_k;
    const uint64_t hk3 = 3ULL * half_k;

    for (size_t idx = gid; idx < half; idx += stride) {
        const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
        const uint64_t base1 = base0 + static_cast<uint64_t>(m);

        ExtField q0_0, t0;
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base0 + j;
                const Fp a = dev_eval_logup_col_fp(col0, r, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            const ExtField g1 = dev_load_smem_ext(s_gp, 0U);
            const ExtField g2 = dev_load_smem_ext(s_gp, 1U);
            const ExtField two_g1 = dev_load_smem_ext(s_gp, 2U);
            const ExtField slam = dev_load_smem_ext(s_gp, 3U);
            q0_0 = g2 - g1 * sa + pa;
            t0 = slam * q0_0 + (two_g1 - sa);
        }
        ExtField q0_1, t1;
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base1 + j;
                const Fp a = dev_eval_logup_col_fp(col0, r, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            const ExtField g1 = dev_load_smem_ext(s_gp, 0U);
            const ExtField g2 = dev_load_smem_ext(s_gp, 1U);
            const ExtField two_g1 = dev_load_smem_ext(s_gp, 2U);
            const ExtField slam = dev_load_smem_ext(s_gp, 3U);
            q0_1 = g2 - g1 * sa + pa;
            t1 = slam * q0_1 + (two_g1 - sa);
        }
        ExtField q1_0, p1_0;
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base0 + j;
                const Fp a = dev_eval_logup_col_fp(col0, r + half_k, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk3, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            const ExtField g1 = dev_load_smem_ext(s_gp, 0U);
            const ExtField g2 = dev_load_smem_ext(s_gp, 1U);
            const ExtField two_g1 = dev_load_smem_ext(s_gp, 2U);
            q1_0 = g2 - g1 * sa + pa;
            p1_0 = two_g1 - sa;
        }
        ExtField q1_1, p1_1;
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base1 + j;
                const Fp a = dev_eval_logup_col_fp(col0, r + half_k, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk3, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            const ExtField g1 = dev_load_smem_ext(s_gp, 0U);
            const ExtField g2 = dev_load_smem_ext(s_gp, 1U);
            const ExtField two_g1 = dev_load_smem_ext(s_gp, 2U);
            q1_1 = g2 - g1 * sa + pa;
            p1_1 = two_g1 - sa;
        }

        ExtField v0 = t0 * q1_0;
        ExtField v1 = t1 * q1_1;
        ExtField v2 = ((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0);

        v0 += p1_0 * q0_0;
        v1 += p1_1 * q0_1;
        v2 += ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0);

        const ExtField w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        dev_accum_smem_ext_slot(s_acc, 0U, tid, w * v0);
        dev_accum_smem_ext_slot(s_acc, 1U, tid, w * v1);
        dev_accum_smem_ext_slot(s_acc, 2U, tid, w * v2);
    }

    ExtField acc0(Fp::from_raw_unchecked(s_acc[(0U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(1U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(2U << 8U) + tid]));
    ExtField acc1(Fp::from_raw_unchecked(s_acc[(3U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(4U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(5U << 8U) + tid]));
    ExtField acc2(Fp::from_raw_unchecked(s_acc[(6U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(7U << 8U) + tid]),
                  Fp::from_raw_unchecked(s_acc[(8U << 8U) + tid]));
    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// FUSED Depth-1 (k == ell - 2, leaf_depth == 1) Multi-Round Fold (S >= 1) directly from Fp (ZERO d_strip writes, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_d1_fold_multi_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half_k,
    size_t out_len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    UnitFpGammaPowers gp,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64 * 3];
    const unsigned tid = threadIdx.x;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t hk2 = 2ULL * half_k;
    const uint64_t hk3 = 3ULL * half_k;

    for (size_t t = gid; t < out_len; t += stride) {
        const uint64_t base = static_cast<uint64_t>(t) << fold_bits;
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base + j;
                const Fp a = dev_eval_logup_col_fp(col0, r, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            p0_out[t] = gp.two_g1 - sa;
            q0_out[t] = gp.g2 - gp.g1 * sa + pa;
        }
        {
            ExtField sa = ExtField::zero();
            ExtField pa = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const ExtField ew = dev_load_smem_ext(s_w, j);
                const uint64_t r = base + j;
                const Fp a = dev_eval_logup_col_fp(col0, r + half_k, 0ULL);
                const Fp b = dev_eval_logup_col_fp(col0, r + hk3, 0ULL);
                const Fp sm = a + b;
                const Fp pr = a * b;
                if (sm.v != 0ULL) sa += ew * sm;
                if (pr.v != 0ULL) pa += ew * pr;
            }
            p1_out[t] = gp.two_g1 - sa;
            q1_out[t] = gp.g2 - gp.g1 * sa + pa;
        }
    }
}

// General fused leaf + Layer-(ell-1) reduction kernel (d_col <= 16, arbitrary Fp/ExtField + p_col + negate_p)
__global__ void logup_gkr_leaf_reduce_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                     uint32_t d_col,
                                                     const ExtField* __restrict__ alphas,
                                                     GpuLogUpColDev p_col,
                                                     uint8_t p_is_const_one,
                                                     uint8_t negate_p,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, strip_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, strip_take + t);
        }
        const ExtField q0 = gamma - val0;
        const ExtField q1 = gamma - val1;
        if (q0.is_zero() || q1.is_zero()) {
            atomicOr(d_pole, 1U);
        }

        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, strip_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p_out[t] = p0 * q1 + p1 * q0;
        q_out[t] = q0 * q1;
    }
}

// Q-only general leaf-strip materializer when p0 == p1 == 1 and d_col >= 2
__global__ void logup_gkr_leaf_strip_q_only_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                           uint32_t d_col,
                                                           const ExtField* __restrict__ alphas,
                                                           uint64_t half,
                                                           uint64_t elem_off,
                                                           size_t elem_take,
                                                           ExtField gamma,
                                                           ExtField* __restrict__ q0_out,
                                                           ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, elem_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, elem_take + t);
        }
        q0_out[t] = gamma - val0;
        q1_out[t] = gamma - val1;
    }
}

// General leaf-strip materializer for Layer k = ell - 1 Round 0
__global__ void logup_gkr_leaf_strip_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                    uint32_t d_col,
                                                    const ExtField* __restrict__ alphas,
                                                    GpuLogUpColDev p_col,
                                                    uint8_t p_is_const_one,
                                                    uint8_t negate_p,
                                                    uint64_t half,
                                                    uint64_t elem_off,
                                                    size_t elem_take,
                                                    ExtField gamma,
                                                    ExtField* __restrict__ p0_out,
                                                    ExtField* __restrict__ q0_out,
                                                    ExtField* __restrict__ p1_out,
                                                    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, elem_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, elem_take + t);
        }
        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, elem_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p0_out[t] = p0;
        q0_out[t] = gamma - val0;
        p1_out[t] = p1;
        q1_out[t] = gamma - val1;
    }
}

struct PreparedLogUpStrip {
    std::array<GpuLogUpColDev, 16> val_devs{};
    uint32_t num_val_cols = 0U;
    GpuLogUpColDev p_dev{};
    uint64_t off = 0ULL;
    size_t take = 0ULL;
    uint32_t slot = 0U;
};

// Helper managing raw source columns on GPU (zero-copy cached when in ScopedGpuTreeDataCache,
// compact u8/u8_4k/u16 cached in HBM3 when Fp fits compactly, resident with pinned upload when small/broadcast,
// or 2-slot async copy-streamed in strips when uncached & huge!)
// Supports jagged zero-padded trailing slices where host_src.{fp,ext}_data.size() < logical_sub_sz!
bool valid_compact_range(const CompactFpRange& range, size_t logical_size) noexcept {
    if (range.source == nullptr || range.elem_count > logical_size) return false;
    const size_t source_size = range.source->m_rows() * range.source->k_data();
    if (range.elem_offset > source_size || range.elem_count > source_size - range.elem_offset) return false;
    if (range.row_stride == 0) return range.row_elems == 0;
    return range.row_elems != 0 && range.row_elems <= range.row_stride &&
        range.elem_count % range.row_elems == 0 && range.elem_count / range.row_elems <= logical_size / range.row_stride;
}

__global__ __launch_bounds__(256) void scatter_compact_rows_kernel(
    const Fp* packed, size_t count, size_t packed_start, size_t row_elems, size_t row_stride,
    size_t first, Fp* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const size_t elem = packed_start + i;
        out[(elem / row_elems) * row_stride + elem % row_elems - first] = packed[i];
    }
}

bool decode_projected_fp(const CompactFpRange& range, size_t first, size_t count, Fp* out,
                         IopGpuContext& ctx, cudaStream_t stream) {
    if (range.row_stride == range.row_elems) {
        const size_t available = first < range.elem_count ? std::min(count, range.elem_count - first) : 0;
        if (available && !cuda_decode_compact_fp_range(*range.source, range.elem_offset + first, available, out, stream)) {
            return false;
        }
        if (available < count) {
            check_cuda(cudaMemsetAsync(out + available, 0, (count - available) * sizeof(Fp), stream), "compact column tail");
        }
        return true;
    }

    // A logical strip maps to one contiguous physical interval, even when
    // it starts or ends inside a row or its zero padding.
    const auto packed_prefix = [&](size_t logical_pos) {
        return std::min(range.elem_count, (logical_pos / range.row_stride) * range.row_elems +
                        std::min(logical_pos % range.row_stride, range.row_elems));
    };
    const size_t begin = packed_prefix(first);
    const size_t end = packed_prefix(first + count);
    check_cuda(cudaMemsetAsync(out, 0, count * sizeof(Fp), stream), "compact column row padding");
    if (begin == end) return true;
    auto& scratch = ctx.compact_pad[stream == ctx.copy_stream ? 1 : 0];
    scratch.ensure(IopGpuContext::kCompactPadElems, "compact padded column scratch");
    for (size_t pos = begin; pos < end;) {
        const size_t take = std::min(end - pos, IopGpuContext::kCompactPadElems);
        if (!cuda_decode_compact_fp_range(*range.source, range.elem_offset + pos, take, scratch.get(), stream)) return false;
        scatter_compact_rows_kernel<<<(take + 255) / 256, 256, 0, stream>>>(
            scratch.get(), take, pos, range.row_elems, range.row_stride, first, out);
        check_cuda(cudaGetLastError(), "compact column row scatter");
        pos += take;
    }
    return true;
}

struct ResidentCompactFp {
    const void* ptr = nullptr;
    size_t count = 0;
    uint8_t mode = 0;
    // The owner travels with a pointer that will be used after unlocking.
    std::shared_ptr<void> owner;
};

ResidentCompactFp resident_compact_fp(const CompactFpRange& range,
                                      const CompactFpRowSource::DeviceRead& read) noexcept {
    if (range.elem_count == 0 || (range.row_elems != range.row_stride && range.elem_count > range.row_elems)) return {};
    using Codec = CompactFpRowSource::Codec;
    ResidentCompactFp resident;
    Codec codec = Codec::IMPLICIT_ZERO;
    size_t width = 0;
    size_t next = range.elem_offset;
    const size_t end = next + range.elem_count;
    for (const auto& seg : read.segments()) {
        if (seg.codec == Codec::IMPLICIT_ZERO) continue;
        if (seg.device_bytes == nullptr || seg.offset > next) return {};
        if (!resident.ptr) {
            codec = seg.codec;
            switch (codec) {
            case Codec::FP64: resident.mode = 0U; break;
            case Codec::U8: resident.mode = 1U; break;
            case Codec::U16: resident.mode = 3U; break;
            default: return {};
            }
            width = CompactFpRowSource::bytes_per_element(codec);
            const auto* ptr = static_cast<const uint8_t*>(seg.device_bytes) + (next - seg.offset) * width;
            if (reinterpret_cast<uintptr_t>(ptr) % width != 0) return {};
            resident.ptr = ptr;
            resident.owner = seg.device_owner;
        } else {
            // Adjacent virtual addresses from distinct allocations do not form one view.
            const auto* expected = static_cast<const uint8_t*>(resident.ptr) + resident.count * width;
            if (seg.offset != next || seg.codec != codec || seg.device_bytes != expected ||
                seg.device_owner.owner_before(resident.owner) || resident.owner.owner_before(seg.device_owner)) return {};
        }
        next = std::min(end, seg.offset + seg.count);
        resident.count = next - range.elem_offset;
    }
    return resident;
}

struct DeviceLogUpColHolder {
    GpuLogUpColSource host_src{};
    DeviceBuf<Fp> d_fp[2];
    DeviceBuf<ExtField> d_ext[2];
    DeviceBuf<ExtField> d_kron_lo;
    DeviceBuf<ExtField> d_kron_hi;
    const Fp* cached_fp_ptr = nullptr;
    const ExtField* cached_ext_ptr = nullptr;
    const void* compact_ptr = nullptr;
    uint8_t compact_mode = 0U;  // 0=none, 1=u8, 2=u8_4k, 3=u16
    bool is_cached = false;
    uint8_t stream_mode = 0U;  // 0=resident/cached/compact, 1=full-streamed, 2=half-streamed (depends on low ell-1 bits)
    uint32_t ell = 0U;
    uint64_t logical_sub_sz = 0ULL;
    size_t valid_fp_elems = 0;

    template <typename T>
    static void copy_padded_strip_async(T* dst,
                                        std::span<const T> host_span,
                                        uint64_t start_idx,
                                        size_t take,
                                        IopGpuContext& ctx,
                                        cudaStream_t target_stream,
                                        const char* what) {
        const size_t avail = (start_idx < static_cast<uint64_t>(host_span.size()))
                                 ? std::min<size_t>(take, host_span.size() - static_cast<size_t>(start_idx))
                                 : 0ULL;
        if (avail > 0ULL) {
            ctx.upload_host_to_dev_on_stream(dst, host_span.data() + static_cast<size_t>(start_idx),
                                             avail * sizeof(T), target_stream, false);
        }
        if (avail < take) {
            check_cuda(cudaMemsetAsync(dst + avail, 0, (take - avail) * sizeof(T), target_stream), what);
        }
    }

    void load_fp_strip(Fp* dst, size_t start, size_t take, IopGpuContext& ctx, cudaStream_t stream) {
        if (host_src.compact_fp.source != nullptr) {
            ARCHZKP_CHECK(decode_projected_fp(host_src.compact_fp, start, take, dst, ctx, stream));
        } else {
            copy_padded_strip_async(dst, host_src.fp_data, start, take, ctx, stream, "logup Fp strip padding");
        }
    }

    void init(const GpuLogUpColSource& s,
              uint32_t tree_ell,
              bool allow_raw_resident,
              size_t max_strip_take,
              std::vector<std::shared_ptr<void>>& compact_device_owners,
              IopGpuContext& ctx) {
        host_src = s;
        ell = tree_ell;
        logical_sub_sz = 1ULL << host_popcount_u64(s.bit_dep_mask);
        valid_fp_elems = s.fp_data.size();
        cached_fp_ptr = nullptr;
        cached_ext_ptr = nullptr;
        compact_ptr = nullptr;
        compact_mode = 0U;
        is_cached = false;
        stream_mode = 0U;

        if (s.col_mode == 1U) {
            ARCHZKP_CHECK(!s.kron_eq_lo.empty() && !s.kron_eq_hi.empty() && is_pow2_u64(s.kron_eq_lo.size()));
            d_kron_lo.alloc(s.kron_eq_lo.size(), "malloc logup kron_lo");
            d_kron_hi.alloc(s.kron_eq_hi.size(), "malloc logup kron_hi");
            ctx.upload_host_to_dev(d_kron_lo.get(), s.kron_eq_lo.data(), s.kron_eq_lo.size() * sizeof(ExtField), false);
            ctx.upload_host_to_dev(d_kron_hi.get(), s.kron_eq_hi.data(), s.kron_eq_hi.size() * sizeof(ExtField), false);
            return;
        }
        if (s.col_mode == 2U) {
            return;
        }
        const bool native = s.compact_fp.source != nullptr;
        if (native) {
            ARCHZKP_CHECK(s.is_fp && s.fp_data.empty() && valid_compact_range(s.compact_fp, logical_sub_sz));
            const auto& range = s.compact_fp;
            auto read = range.source->lock_device_segments_in_range(range.elem_offset, range.elem_count);
            auto resident = resident_compact_fp(range, read);
            if (resident.ptr != nullptr) {
                read.mark_cuda_work();
                compact_device_owners.push_back(std::move(resident.owner));
                is_cached = true;
                valid_fp_elems = resident.count;
                compact_mode = resident.mode;
                if (resident.mode == 0) cached_fp_ptr = static_cast<const Fp*>(resident.ptr);
                else compact_ptr = resident.ptr;
                return;
            }
        } else if (s.is_fp) {
            if (s.fp_data.size() <= static_cast<size_t>(logical_sub_sz)) {
                cached_fp_ptr = ctx.lookup_cached_dev_ptr(s.fp_data.data(), s.fp_data.size());
                if (cached_fp_ptr != nullptr) {
                    is_cached = true;
                    return;
                }
                if (ctx.lookup_compact_dev_ptr(s.fp_data.data(), s.fp_data.size(), compact_ptr, compact_mode)) {
                    is_cached = true;
                    return;
                }
            }
        } else {
            if (s.ext_data.size() <= static_cast<size_t>(logical_sub_sz)) {
                cached_ext_ptr = ctx.lookup_cached_dev_ptr(s.ext_data.data(), s.ext_data.size());
                if (cached_ext_ptr != nullptr) {
                    is_cached = true;
                    return;
                }
            }
        }

        const uint64_t full_mask = (tree_ell >= 64U) ? ~0ULL : ((1ULL << tree_ell) - 1ULL);
        const uint64_t half_lo_mask = (tree_ell >= 1U) ? ((1ULL << (tree_ell - 1U)) - 1ULL) : 0ULL;
        const bool is_full = (s.bit_dep_mask == full_mask);
        const bool is_half_lo = (tree_ell >= 1U && s.bit_dep_mask == half_lo_mask);

        if ((is_full || is_half_lo) && (!allow_raw_resident || native)) {
            if (is_full) {
                stream_mode = 1U;
                if (s.is_fp) {
                    d_fp[0].alloc(2ULL * max_strip_take, "malloc logup strip col fp0");
                    d_fp[1].alloc(2ULL * max_strip_take, "malloc logup strip col fp1");
                } else {
                    d_ext[0].alloc(2ULL * max_strip_take, "malloc logup strip col ext0");
                    d_ext[1].alloc(2ULL * max_strip_take, "malloc logup strip col ext1");
                }
            } else {
                stream_mode = 2U;
                if (s.is_fp) {
                    d_fp[0].alloc(max_strip_take, "malloc logup half-strip col fp0");
                    d_fp[1].alloc(max_strip_take, "malloc logup half-strip col fp1");
                } else {
                    d_ext[0].alloc(max_strip_take, "malloc logup half-strip col ext0");
                    d_ext[1].alloc(max_strip_take, "malloc logup half-strip col ext1");
                }
            }
        } else {
            stream_mode = 0U;
            if (s.is_fp) {
                d_fp[0].alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col fp");
                load_fp_strip(d_fp[0].get(), 0, static_cast<size_t>(logical_sub_sz), ctx, ctx.stream);
            } else {
                d_ext[0].alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col ext");
                copy_padded_strip_async(d_ext[0].get(), s.ext_data, 0ULL, static_cast<size_t>(logical_sub_sz),
                                        ctx, ctx.stream, "memset logup res col ext");
            }
        }
    }

    void ensure_multi_strip_cap(uint32_t num_stripes, size_t take) {
        if (stream_mode == 1U) {
            const size_t tot = static_cast<size_t>(num_stripes) * take;
            if (host_src.is_fp) {
                d_fp[0].ensure(tot, "ensure logup multi-strip col fp0");
                d_fp[1].ensure(tot, "ensure logup multi-strip col fp1");
            } else {
                d_ext[0].ensure(tot, "ensure logup multi-strip col ext0");
                d_ext[1].ensure(tot, "ensure logup multi-strip col ext1");
            }
        } else if (stream_mode == 2U) {
            ARCHZKP_CHECK(num_stripes >= 2U && (num_stripes & 1U) == 0U);
            const size_t tot = static_cast<size_t>(num_stripes >> 1U) * take;
            if (host_src.is_fp) {
                d_fp[0].ensure(tot, "ensure logup half-strip col fp0");
                d_fp[1].ensure(tot, "ensure logup half-strip col fp1");
            } else {
                d_ext[0].ensure(tot, "ensure logup half-strip col ext0");
                d_ext[1].ensure(tot, "ensure logup half-strip col ext1");
            }
        }
    }

    GpuLogUpColDev prepare_multi_strip(uint64_t stride_elems,
                                       uint32_t num_stripes,
                                       uint64_t off,
                                       size_t take,
                                       IopGpuContext& ctx,
                                       uint32_t slot = 0U,
                                       cudaStream_t target_stream = nullptr) {
        const cudaStream_t st = (target_stream != nullptr) ? target_stream : ctx.stream;
        GpuLogUpColDev dev{};
        dev.scale = host_src.scale;
        dev.shift = host_src.shift;
        dev.pair_scale = host_src.pair_scale;
        dev.pair_shift = host_src.pair_shift;
        dev.pair_ext_scale0 = host_src.pair_ext_scale0;
        dev.pair_ext_scale1 = host_src.pair_ext_scale1;
        dev.half_mask = (ell >= 1U) ? (1ULL << (ell - 1U)) : 0ULL;
        dev.is_fp = host_src.is_fp ? 1U : 0U;
        dev.has_msb_pair = host_src.has_msb_pair;
        dev.col_mode = host_src.col_mode;

        if (host_src.col_mode == 1U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.kron_lo_ptr = d_kron_lo.get();
            dev.kron_hi_ptr = d_kron_hi.get();
            dev.kron_lo_mask = host_src.kron_eq_lo.size() - 1ULL;
            dev.kron_m_lo = host_src.kron_m_lo;
            return dev;
        }
        if (host_src.col_mode == 2U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            return dev;
        }
        if (is_cached) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            if (compact_mode != 0U) {
                dev.compact_mode = compact_mode;
                if (compact_mode == 3U) {
                    dev.u16_ptr = static_cast<const uint16_t*>(compact_ptr);
                } else {
                    dev.u8_ptr = static_cast<const uint8_t*>(compact_ptr);
                }
                dev.valid_len = valid_fp_elems;
            } else {
                dev.fp_ptr = cached_fp_ptr;
                dev.ext_ptr = cached_ext_ptr;
                dev.valid_len = host_src.is_fp ? valid_fp_elems
                                               : static_cast<uint64_t>(host_src.ext_data.size());
            }
            return dev;
        }
        if (stream_mode == 1U) {
            dev.is_strip_contig = 1U;
            dev.valid_len = ~0ULL;
            const size_t tot = static_cast<size_t>(num_stripes) * take;
            if (host_src.is_fp) {
                d_fp[slot].ensure(tot, "ensure logup multi-strip col fp");
                for (uint32_t s = 0U; s < num_stripes; ++s) {
                    load_fp_strip(d_fp[slot].get() + static_cast<size_t>(s) * take, static_cast<uint64_t>(s) * stride_elems + off, take, ctx, st);
                }
                dev.fp_ptr = d_fp[slot].get();
            } else {
                d_ext[slot].ensure(tot, "ensure logup multi-strip col ext");
                for (uint32_t s = 0U; s < num_stripes; ++s) {
                    copy_padded_strip_async(
                        d_ext[slot].get() + static_cast<size_t>(s) * take,
                        host_src.ext_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, st, "memset logup multi-strip ext");
                }
                dev.ext_ptr = d_ext[slot].get();
            }
        } else if (stream_mode == 2U) {
            ARCHZKP_CHECK(num_stripes >= 2U && (num_stripes & 1U) == 0U);
            const uint32_t half_stripes = num_stripes >> 1U;
            const size_t tot = static_cast<size_t>(half_stripes) * take;
            dev.is_strip_contig = 2U;
            dev.strip_take = tot;
            dev.valid_len = ~0ULL;
            if (host_src.is_fp) {
                d_fp[slot].ensure(tot, "ensure logup half-strip col fp");
                for (uint32_t s = 0U; s < half_stripes; ++s) {
                    load_fp_strip(d_fp[slot].get() + static_cast<size_t>(s) * take, static_cast<uint64_t>(s) * stride_elems + off, take, ctx, st);
                }
                dev.fp_ptr = d_fp[slot].get();
            } else {
                d_ext[slot].ensure(tot, "ensure logup half-strip col ext");
                for (uint32_t s = 0U; s < half_stripes; ++s) {
                    copy_padded_strip_async(
                        d_ext[slot].get() + static_cast<size_t>(s) * take,
                        host_src.ext_data,
                        static_cast<uint64_t>(s) * stride_elems + off,
                        take, ctx, st, "memset logup half-strip ext");
                }
                dev.ext_ptr = d_ext[slot].get();
            }
        } else {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = d_fp[0].get();
            dev.ext_ptr = d_ext[0].get();
            dev.valid_len = ~0ULL;
        }
        return dev;
    }

    GpuLogUpColDev prepare_strip(uint64_t half,
                                 uint64_t off,
                                 size_t take,
                                 IopGpuContext& ctx,
                                 uint32_t slot = 0U,
                                 cudaStream_t target_stream = nullptr) {
        return prepare_multi_strip(half, 2U, off, take, ctx, slot, target_stream);
    }
};

constexpr uint64_t kLogUpSourceStripLeaves = 1ULL << 23;
constexpr uint64_t kLogUpTreeHeadroom = 768ULL << 20;

enum class LogUpSourceMode { Streamed, Resident };

struct LogUpSourceVram {
    uint64_t resident = 0;
    uint64_t streamed = 0;
    bool uses_strips = false;
    bool valid = true;

    uint64_t required() const noexcept {
        return std::min(streamed, resident);
    }

    uint64_t bytes_for(LogUpSourceMode mode) const noexcept {
        return mode == LogUpSourceMode::Resident ? resident : streamed;
    }
};

bool cached_logup_fp(const GpuLogUpColSource& col, const IopGpuContext& ctx,
                     std::span<const Fp> prospective) noexcept {
    if (col.fp_data.empty()) return false;
    if (!prospective.empty() && col.fp_data.size() <= prospective.size()) {
        const auto begin = reinterpret_cast<uintptr_t>(prospective.data());
        const auto ptr = reinterpret_cast<uintptr_t>(col.fp_data.data());
        if (ptr >= begin && ptr - begin <= prospective.size_bytes() - col.fp_data.size_bytes()) return true;
    }
    const void* compact = nullptr;
    uint8_t mode = 0U;
    return ctx.lookup_cached_dev_ptr(col.fp_data.data(), col.fp_data.size()) != nullptr ||
        ctx.lookup_compact_dev_ptr(col.fp_data.data(), col.fp_data.size(), compact, mode);
}

LogUpSourceVram logup_source_vram(const GpuLogUpSegmentSource& src, const IopGpuContext& ctx,
                                std::span<const Fp> prospective = {}) noexcept {
    LogUpSourceVram bytes;
    if (src.num_rows < 2 || src.num_rows > (1ULL << 40) || !is_pow2_u64(src.num_rows) ||
        src.val_cols.empty() || src.val_cols.size() > 16 || src.alphas.size() + 1 != src.val_cols.size()) {
        bytes.valid = false;
        return bytes;
    }

    const uint64_t full_mask = src.num_rows - 1;
    const uint64_t half_mask = full_mask >> 1;
    const uint64_t strip_leaves = std::min(src.num_rows, kLogUpSourceStripLeaves);
    bool needs_host_decode = false;
    bool needs_row_padding = false;
    auto add_both = [&](uint64_t n) {
        bytes.resident += n;
        bytes.streamed += n;
    };
    auto add_column = [&](const GpuLogUpColSource& col) {
        const uint64_t len = 1ULL << host_popcount_u64(col.bit_dep_mask & full_mask);
        if ((col.bit_dep_mask & ~full_mask) != 0) {
            bytes.valid = false;
            return;
        }
        if (col.col_mode == 2U) return;
        if (col.col_mode == 1U) {
            const uint64_t lo = col.kron_eq_lo.size();
            const uint64_t hi = col.kron_eq_hi.size();
            if (!is_pow2_u64(lo) || !is_pow2_u64(hi) || lo > len || len / lo != hi ||
                col.kron_m_lo != log2_exact_u64(lo)) {
                bytes.valid = false;
                return;
            }
            add_both((lo + hi) * sizeof(ExtField));
            return;
        }
        const bool native = col.compact_fp.source != nullptr;
        if (native) {
            const auto& range = col.compact_fp;
            if (!col.is_fp || !col.fp_data.empty() || !col.ext_data.empty() || !valid_compact_range(range, len)) {
                bytes.valid = false;
                return;
            }
            const auto read = range.source->lock_device_segments_in_range(range.elem_offset, range.elem_count);
            if (resident_compact_fp(range, read).ptr != nullptr) return;
            needs_row_padding |= range.row_elems != range.row_stride;
            for (const auto& seg : read.segments()) {
                needs_host_decode |= seg.device_bytes == nullptr && seg.codec != CompactFpRowSource::Codec::IMPLICIT_ZERO;
            }
        } else if (col.col_mode != 0U || (col.is_fp ? col.fp_data.size() : col.ext_data.size()) > len) {
            bytes.valid = false;
            return;
        } else if (col.is_fp ? cached_logup_fp(col, ctx, prospective)
                              : ctx.lookup_cached_dev_ptr(col.ext_data.data(), col.ext_data.size()) != nullptr) {
            return;
        }

        const bool full = col.bit_dep_mask == full_mask;
        const bool low_half = col.bit_dep_mask == half_mask;
        const uint64_t width = col.is_fp ? sizeof(Fp) : sizeof(ExtField);
        if (full || low_half) {
            const uint64_t strip_bytes = (full ? 2 * strip_leaves : strip_leaves) * width;
            bytes.streamed += strip_bytes;
            bytes.resident += native ? strip_bytes : len * width;
            bytes.uses_strips = true;
        } else {
            add_both(len * width);
        }
    };
    for (const auto& col : src.val_cols) add_column(col);
    if (!src.p_is_const_one) add_column(src.p_col);
    const bool unit_fp_fast = src.p_is_const_one && !src.negate_p && src.val_cols.size() == 1 &&
        (src.val_cols[0].is_fp || src.val_cols[0].col_mode == 2U);
    if (!unit_fp_fast) {
        add_both(src.val_cols.size() * 2 * sizeof(GpuLogUpColDev) + src.alphas.size_bytes());
    }
    if (needs_row_padding) add_both(2 * IopGpuContext::kCompactPadElems * sizeof(Fp));
    if (needs_host_decode) add_both(128ULL << 20);
    // Include context allocations and allocation granularity for small source buffers.
    add_both(2ULL << 20);
    return bytes;
}

struct DeviceLogUpSourceBundle {
    uint64_t num_rows = 0ULL;
    uint32_t ell = 0U;
    bool negate_p = false;
    bool p_is_const_one = false;
    bool is_unit_p = false;
    bool is_unit_fp_fast = false;
    bool any_streamed = false;
    ExtField gamma = ExtField::zero();
    ExtField two_gamma = ExtField::zero();
    ExtField gamma2 = ExtField::zero();
    UnitFpGammaPowers gamma_pows{};
    uint8_t gamma_is_base = 0U;

    std::vector<std::shared_ptr<void>> compact_device_owners;
    std::vector<DeviceLogUpColHolder> val_holders;
    DeviceLogUpColHolder p_holder;
    DeviceBuf<GpuLogUpColDev> d_val_devs[2];
    DeviceBuf<ExtField> d_alphas;

    void init(const GpuLogUpSegmentSource& src,
              LogUpSourceMode mode,
              size_t max_strip_take,
              uint64_t reserve_bytes,
              IopGpuContext& ctx) {
        ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
        ARCHZKP_CHECK(!src.val_cols.empty() && src.val_cols.size() <= 16U);
        num_rows = src.num_rows;
        ell = log2_exact_u64(num_rows);
        negate_p = src.negate_p;
        p_is_const_one = src.p_is_const_one;
        is_unit_p = (p_is_const_one && !negate_p);
        gamma = src.gamma;
        gamma_pows = make_unit_fp_gamma_powers(gamma);
        two_gamma = gamma_pows.two_g1;
        gamma2 = gamma_pows.g2;
        gamma_is_base = (gamma.c1.v == 0ULL && gamma.c2.v == 0ULL) ? 1U : 0U;
        is_unit_fp_fast = (is_unit_p && src.val_cols.size() == 1U &&
                           (src.val_cols[0].is_fp || src.val_cols[0].col_mode == 2U));

        const auto bytes = logup_source_vram(src, ctx);
        ARCHZKP_CHECK(bytes.valid && cuda_query_free_vram_bytes() >= reserve_bytes + bytes.bytes_for(mode));
        const bool keep_res = mode == LogUpSourceMode::Resident;

        any_streamed = false;
        val_holders.resize(src.val_cols.size());
        for (size_t c = 0; c < src.val_cols.size(); ++c) {
            val_holders[c].init(src.val_cols[c], ell, keep_res, max_strip_take, compact_device_owners, ctx);
            if (val_holders[c].stream_mode != 0U) any_streamed = true;
        }
        if (!p_is_const_one) {
            p_holder.init(src.p_col, ell, keep_res, max_strip_take, compact_device_owners, ctx);
            if (p_holder.stream_mode != 0U) any_streamed = true;
        }
        if (!is_unit_fp_fast) {
            d_val_devs[0].alloc(src.val_cols.size(), "malloc logup d_val_devs0");
            d_val_devs[1].alloc(src.val_cols.size(), "malloc logup d_val_devs1");
            if (!src.alphas.empty()) {
                d_alphas.alloc(src.alphas.size(), "malloc logup d_alphas");
                check_cuda(cudaMemcpyAsync(d_alphas.get(), src.alphas.data(),
                                           src.alphas.size() * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                           "memcpy logup d_alphas");
            }
        }
    }

    void ensure_multi_strip_cap(uint32_t num_stripes, size_t max_take) {
        for (auto& h : val_holders) {
            h.ensure_multi_strip_cap(num_stripes, max_take);
        }
        if (!p_is_const_one) {
            p_holder.ensure_multi_strip_cap(num_stripes, max_take);
        }
    }

    PreparedLogUpStrip prefetch_multi_strip(uint64_t stride_elems,
                                            uint32_t num_stripes,
                                            uint64_t off,
                                            size_t take,
                                            uint32_t slot,
                                            cudaStream_t copy_st,
                                            IopGpuContext& ctx) {
        PreparedLogUpStrip prep{};
        prep.num_val_cols = static_cast<uint32_t>(val_holders.size());
        prep.off = off;
        prep.take = take;
        prep.slot = slot;
        for (size_t c = 0; c < val_holders.size(); ++c) {
            prep.val_devs[c] =
                val_holders[c].prepare_multi_strip(stride_elems, num_stripes, off, take, ctx, slot, copy_st);
        }
        if (!p_is_const_one) {
            prep.p_dev = p_holder.prepare_multi_strip(stride_elems, num_stripes, off, take, ctx, slot, copy_st);
        }
        return prep;
    }

    void launch_leaf_reduce_strip_prepared(const PreparedLogUpStrip& prep,
                                           ExtField* d_p_out,
                                           ExtField* d_q_out,
                                           uint32_t* d_pole,
                                           IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((prep.take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            logup_gkr_leaf_reduce_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                prep.val_devs[0], half, prep.off, prep.take, gamma, two_gamma, gamma2, gamma_is_base,
                d_p_out, d_q_out, d_pole);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_unit_fp_kernel");
            return;
        }
        ctx.upload_host_to_dev(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                               prep.num_val_cols * sizeof(GpuLogUpColDev), false);
        logup_gkr_leaf_reduce_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(), prep.p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, prep.off, prep.take, gamma,
            d_p_out, d_q_out, d_pole);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_general_kernel");
    }

    void launch_leaf_reduce_depth_strip_prepared(uint32_t reduce_depth,
                                                 const PreparedLogUpStrip& prep,
                                                 ExtField* d_p_out,
                                                 ExtField* d_q_out,
                                                 uint32_t* d_pole,
                                                 IopGpuContext& ctx) {
        ARCHZKP_CHECK(reduce_depth >= 1U && reduce_depth <= ell);
        if (reduce_depth == 1U) {
            launch_leaf_reduce_strip_prepared(prep, d_p_out, d_q_out, d_pole, ctx);
            return;
        }
        const uint64_t stride_elems = num_rows >> reduce_depth;
        if (any_streamed && (reduce_depth == 4U || reduce_depth == 5U)) {
            if (is_unit_fp_fast) {
                constexpr size_t tile = kLogUpTileNodes<true>;
                const unsigned blocks = static_cast<unsigned>((prep.take + tile - 1ULL) / tile);
                logup_gkr_leaf_reduce_streamed_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
                    nullptr, 0U, nullptr, prep.val_devs[0], true, false, reduce_depth,
                    stride_elems, prep.off, prep.take, gamma_pows, gamma_is_base, d_p_out, d_q_out, d_pole);
            } else {
                ctx.upload_host_to_dev(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                                       prep.num_val_cols * sizeof(GpuLogUpColDev), false);
                constexpr size_t tile = kLogUpTileNodes<false>;
                const unsigned blocks = static_cast<unsigned>((prep.take + tile - 1ULL) / tile);
                logup_gkr_leaf_reduce_streamed_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
                    d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(), prep.p_dev,
                    p_is_const_one, negate_p, reduce_depth, stride_elems, prep.off, prep.take,
                    gamma_pows, 0U, d_p_out, d_q_out, d_pole);
            }
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_streamed_kernel");
            return;
        }
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((prep.take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            logup_gkr_leaf_reduce_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                prep.val_devs[0], reduce_depth, stride_elems, prep.off, prep.take, gamma_pows, gamma_is_base,
                d_p_out, d_q_out, d_pole);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_multi_unit_fp_kernel");
            return;
        }
        ctx.upload_host_to_dev(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                               prep.num_val_cols * sizeof(GpuLogUpColDev), false);
        logup_gkr_leaf_reduce_multi_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(), prep.p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, reduce_depth, stride_elems, prep.off, prep.take, gamma,
            d_p_out, d_q_out, d_pole);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_multi_general_kernel");
    }

    template <typename ConsumeStrip>
    void for_each_reduced_strip(uint32_t reduce_depth, size_t cap, IopGpuContext& ctx, ConsumeStrip&& consume) {
        const uint64_t stride_elems = num_rows >> reduce_depth;
        const uint32_t num_stripes = 1U << reduce_depth;
        if (!any_streamed || stride_elems <= cap) {
            for (uint64_t off = 0ULL; off < stride_elems; off += cap) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(cap, stride_elems - off));
                consume(prefetch_multi_strip(stride_elems, num_stripes, off, take, 0U, ctx.stream, ctx));
            }
            return;
        }

        ensure_multi_strip_cap(num_stripes, cap);
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            check_cuda(cudaEventRecord(ctx.ev_comp_done[slot], ctx.stream), "logup build record initial compute");
        }
        DualStreamGuard guard{ctx};
        auto prefetch = [&](uint64_t off, uint32_t slot) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(cap, stride_elems - off));
            check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "logup build wait compute");
            auto prep = prefetch_multi_strip(stride_elems, num_stripes, off, take, slot, ctx.copy_stream, ctx);
            check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "logup build record H2D");
            return prep;
        };
        auto prep = prefetch(0ULL, 0U);
        for (uint64_t off = 0ULL; off < stride_elems; off += cap) {
            const uint32_t slot = prep.slot;
            check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[slot], 0U), "logup build wait H2D");
            consume(prep);
            check_cuda(cudaEventRecord(ctx.ev_comp_done[slot], ctx.stream), "logup build record compute");
            if (off + cap < stride_elems) prep = prefetch(off + cap, slot ^ 1U);
        }
        guard.active = false;
    }

    void launch_leaf_strip_q_only_materialize_prepared(const PreparedLogUpStrip& prep,
                                                       ExtField* d_q0,
                                                       ExtField* d_q1,
                                                       IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((prep.take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            logup_gkr_leaf_strip_q_only_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                prep.val_devs[0], half, prep.off, prep.take, gamma, d_q0, d_q1);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_q_only_unit_fp_kernel");
            return;
        }
        check_cuda(cudaMemcpyAsync(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                                   prep.num_val_cols * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup q_only d_val_devs");
        logup_gkr_leaf_strip_q_only_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(),
            half, prep.off, prep.take, gamma, d_q0, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_q_only_general_kernel");
    }

    void launch_leaf_strip_q_only_materialize(uint64_t elem_off,
                                              size_t elem_take,
                                              ExtField* d_q0,
                                              ExtField* d_q1,
                                              IopGpuContext& ctx) {
        const PreparedLogUpStrip prep =
            prefetch_multi_strip(num_rows >> 1, 2U, elem_off, elem_take, 0U, ctx.stream, ctx);
        launch_leaf_strip_q_only_materialize_prepared(prep, d_q0, d_q1, ctx);
    }

    void launch_leaf_strip_materialize_prepared(const PreparedLogUpStrip& prep,
                                                ExtField* d_p0,
                                                ExtField* d_q0,
                                                ExtField* d_p1,
                                                ExtField* d_q1,
                                                IopGpuContext& ctx) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((prep.take + 255ULL) / 256ULL, 65535ULL));
        check_cuda(cudaMemcpyAsync(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                                   prep.num_val_cols * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup strip d_val_devs");
        logup_gkr_leaf_strip_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(), prep.p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, prep.off, prep.take, gamma,
            d_p0, d_q0, d_p1, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_general_kernel");
    }

    void launch_leaf_strip_materialize(uint64_t elem_off,
                                       size_t elem_take,
                                       ExtField* d_p0,
                                       ExtField* d_q0,
                                       ExtField* d_p1,
                                       ExtField* d_q1,
                                       IopGpuContext& ctx) {
        const PreparedLogUpStrip prep =
            prefetch_multi_strip(num_rows >> 1, 2U, elem_off, elem_take, 0U, ctx.stream, ctx);
        launch_leaf_strip_materialize_prepared(prep, d_p0, d_q0, d_p1, d_q1, ctx);
    }

    void launch_layer_strip_materialize_prepared(uint32_t k,
                                                 uint32_t leaf_depth,
                                                 const PreparedLogUpStrip& prep,
                                                 ExtField* d_p0,
                                                 ExtField* d_q0,
                                                 ExtField* d_p1,
                                                 ExtField* d_q1,
                                                 IopGpuContext& ctx) {
        ARCHZKP_CHECK(leaf_depth >= 1U && k + 1U + leaf_depth == ell);
        const uint64_t half_k = 1ULL << k;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((prep.take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            logup_gkr_layer_strip_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                prep.val_devs[0], leaf_depth, half_k, prep.off, prep.take, gamma_pows, d_p0, d_q0, d_p1, d_q1);
            check_cuda(cudaGetLastError(), "logup_gkr_layer_strip_unit_fp_kernel");
            return;
        }
        check_cuda(cudaMemcpyAsync(d_val_devs[prep.slot].get(), prep.val_devs.data(),
                                   prep.num_val_cols * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy logup layer strip d_val_devs");
        logup_gkr_layer_strip_general_kernel<<<blocks, 256, 0, ctx.stream>>>(
            d_val_devs[prep.slot].get(), prep.num_val_cols, d_alphas.get(), prep.p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, leaf_depth, half_k, prep.off, prep.take, gamma,
            d_p0, d_q0, d_p1, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_layer_strip_general_kernel");
    }

    // Materialize a strip of layer (k + 1) children (leaf_depth = ell - 1 - k >= 1) directly from raw leaves!
    void launch_layer_strip_materialize(uint32_t k,
                                        uint32_t leaf_depth,
                                        uint64_t elem_off,
                                        size_t elem_take,
                                        ExtField* d_p0,
                                        ExtField* d_q0,
                                        ExtField* d_p1,
                                        ExtField* d_q1,
                                        IopGpuContext& ctx) {
        ARCHZKP_CHECK(leaf_depth >= 1U && k + 1U + leaf_depth == ell);
        const uint64_t half_k = 1ULL << k;
        const uint32_t num_stripes = 1U << (leaf_depth + 1U);
        const PreparedLogUpStrip prep =
            prefetch_multi_strip(half_k, num_stripes, elem_off, elem_take, 0U, ctx.stream, ctx);
        launch_layer_strip_materialize_prepared(k, leaf_depth, prep, d_p0, d_q0, d_p1, d_q1, ctx);
    }
};

// ============================================================================
// GPU LogUp* Pushforward & Generalized Multi-Round Jagged Sum-Check Kernels
// ============================================================================

__device__ __forceinline__ void dev_atomic_add_fp(uint64_t* addr, Fp delta) {
    if (delta.v == 0ULL) return;
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old_val = *uaddr;
    while (true) {
        const Fp next_fp = Fp::from_raw_unchecked(static_cast<uint64_t>(old_val)) + delta;
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next_fp.v));
        if (old_val == assumed) break;
    }
}

__global__ __launch_bounds__(256) void logup_star_pushforward_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    ExtField beta,
    uint64_t table_size,
    ExtField* __restrict__ m_push,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t local_i = gid; local_i < count; local_i += stride) {
        Fp k_fp = idx1[local_i] * scale1 + shift;
        if (idx2 != nullptr) {
            k_fp += idx2[local_i] * scale2;
        }
        const uint64_t k = k_fp.v;
        if (k >= table_size) {
            atomicOr(d_oob, 1U);
            continue;
        }
        const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
        const ExtField w = beta * (eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo]);
        const uint32_t kb = static_cast<uint32_t>(k);

        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, kb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        ExtField sum = w;
        unsigned rem = peers & ~(1U << leader);
        while (rem != 0U) {
            const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
            const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
            const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
            const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
            if (lane == leader) {
                sum.c0 += Fp::from_raw_unchecked(r0);
                sum.c1 += Fp::from_raw_unchecked(r1);
                sum.c2 += Fp::from_raw_unchecked(r2);
            }
            rem &= (rem - 1U);
        }
        if (lane == leader) {
            dev_atomic_add_fp(&m_push[kb].c0.v, sum.c0);
            dev_atomic_add_fp(&m_push[kb].c1.v, sum.c1);
            dev_atomic_add_fp(&m_push[kb].c2.v, sum.c2);
        }
    }
}

static_assert(sizeof(unsigned long long) == 8ULL && sizeof(unsigned int) == 4ULL,
              "Carry-safe atomic pushforward requires 64-bit unsigned long long and 32-bit unsigned int");
static_assert(sizeof(ExtField) == 24ULL && offsetof(ExtField, c0) == 0ULL &&
                  offsetof(ExtField, c1) == 8ULL && offsetof(ExtField, c2) == 16ULL,
              "ExtField layout mismatch");

__device__ __forceinline__ void dev_atomic_add_u96(unsigned long long* lo_addr,
                                                   unsigned int* hi_addr,
                                                   uint64_t val) {
    if (val == 0ULL) return;
    const unsigned long long d = static_cast<unsigned long long>(val);
    const unsigned long long old = atomicAdd(lo_addr, d);
    if (old + d < old) {
        atomicAdd(hi_addr, 1U);
    }
}

// L2-resident carry-safe hardware-atomic LogUp* pushforward (<= 38 MiB total across R replicas, 0 CAS retries!).
__global__ __launch_bounds__(256) void logup_star_pushforward_l2_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    uint64_t table_size,
    uint32_t replica_mask,
    unsigned long long* __restrict__ d_lo,
    unsigned int* __restrict__ d_hi,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const uint32_t warp_gid = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const uint64_t rep = static_cast<uint64_t>(warp_gid & replica_mask);
    const uint64_t rep_off = rep * table_size * 3ULL;
    unsigned long long* __restrict__ my_lo = d_lo + rep_off;
    unsigned int* __restrict__ my_hi = d_hi + rep_off;

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t warp_base_gid = gid & ~size_t(31);
    const size_t count_aligned = (count + 31ULL) & ~size_t(31);

    for (size_t base_i = warp_base_gid; base_i < count_aligned; base_i += stride) {
        const size_t local_i = base_i + lane;
        bool valid = (local_i < count);
        uint32_t kb = 0U;
        ExtField w = ExtField::zero();
        if (valid) {
            Fp k_fp = idx1[local_i] * scale1 + shift;
            if (idx2 != nullptr) {
                k_fp += idx2[local_i] * scale2;
            }
            const uint64_t k = k_fp.v;
            if (k >= table_size) {
                atomicOr(d_oob, 1U);
                valid = false;
            } else {
                const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
                w = eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo];
                kb = static_cast<uint32_t>(k);
            }
        }

        const unsigned valid_mask = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned peers = __match_any_sync(valid_mask, kb);
            const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
            ExtField sum = w;
            unsigned rem = peers & ~(1U << leader);
            while (rem != 0U) {
                const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
                const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
                const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
                const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
                if (lane == leader) {
                    sum.c0 += Fp::from_raw_unchecked(r0);
                    sum.c1 += Fp::from_raw_unchecked(r1);
                    sum.c2 += Fp::from_raw_unchecked(r2);
                }
                rem &= (rem - 1U);
            }
            if (lane == leader) {
                const uint64_t b = static_cast<uint64_t>(kb) * 3ULL;
                dev_atomic_add_u96(my_lo + b + 0ULL, my_hi + b + 0ULL, sum.c0.v);
                dev_atomic_add_u96(my_lo + b + 1ULL, my_hi + b + 1ULL, sum.c1.v);
                dev_atomic_add_u96(my_lo + b + 2ULL, my_hi + b + 2ULL, sum.c2.v);
            }
        }
        __syncwarp(0xFFFFFFFFU);
    }
}

__global__ __launch_bounds__(256) void reduce_pushforward_carry_replicas_kernel(
    const unsigned long long* __restrict__ d_lo,
    const unsigned int* __restrict__ d_hi,
    uint64_t table_size,
    uint32_t num_replicas,
    ExtField* __restrict__ m_push_inout) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (uint64_t k = gid; k < table_size; k += stride) {
        ExtField acc = m_push_inout[k];
#pragma unroll 1
        for (uint32_t r = 0U; r < num_replicas; ++r) {
            const uint64_t base = (static_cast<uint64_t>(r) * table_size + k) * 3ULL;
            acc.c0 += Fp::from_raw_unchecked(
                detail::reduce128_raw(static_cast<uint64_t>(d_lo[base + 0ULL]),
                                      static_cast<uint64_t>(d_hi[base + 0ULL])));
            acc.c1 += Fp::from_raw_unchecked(
                detail::reduce128_raw(static_cast<uint64_t>(d_lo[base + 1ULL]),
                                      static_cast<uint64_t>(d_hi[base + 1ULL])));
            acc.c2 += Fp::from_raw_unchecked(
                detail::reduce128_raw(static_cast<uint64_t>(d_lo[base + 2ULL]),
                                      static_cast<uint64_t>(d_hi[base + 2ULL])));
        }
        m_push_inout[k] = acc;
    }
}

struct GpuJaggedActiveTerm {
    uint64_t start_offset = 0ULL;
    uint64_t row_len_2d = 0ULL;
    uint64_t lo_mask = 0ULL;
    uint64_t eq_off0 = 0ULL;  // 1D: eq_lo_off, 2D: eq_rows_off
    uint64_t eq_off1 = 0ULL;  // 1D: eq_hi_off, 2D: eq_clo_off
    uint64_t eq_off2 = 0ULL;  // 1D: 0,         2D: eq_chi_off
    uint32_t m_lo = 0U;
    uint8_t is_2d = 0U;
    uint8_t pad0 = 0U;
    uint16_t pad1 = 0U;
};

struct GpuJaggedSeg {
    uint64_t start = 0ULL;
    uint64_t end = 0ULL;
    uint32_t list_beg = 0U;
    uint32_t list_end = 0U;
};

struct GpuJaggedSourceSeg {
    uint64_t begin;
    uint64_t end;
    const uint8_t* bytes;
    CompactFpRowSource::Codec codec;
};

struct GpuJaggedCompactInput {
    const GpuJaggedSourceSeg* segs;
    uint32_t count;
};

template <typename T>
__device__ __forceinline__ T dev_load_jagged_integer(const uint8_t* bytes, size_t index) {
    if ((reinterpret_cast<uintptr_t>(bytes) & (sizeof(T) - 1U)) == 0U) {
        return reinterpret_cast<const T*>(bytes)[index];
    }
    const uint8_t* p = bytes + index * sizeof(T);
    T value = 0;
#pragma unroll
    for (unsigned i = 0; i < sizeof(T); ++i) {
        value |= static_cast<T>(p[i]) << (8U * i);
    }
    return value;
}

__device__ __forceinline__ uint64_t dev_jagged_signed_to_raw(int32_t value) {
    const int64_t wide = value;
    return wide < 0 ? GOLDILOCKS_P - static_cast<uint64_t>(-wide) : static_cast<uint64_t>(wide);
}

__device__ __forceinline__ Fp dev_read_jagged_fp(const Fp* __restrict__ fp, size_t local, uint64_t) {
    return fp[local];
}

__device__ __forceinline__ Fp dev_read_jagged_fp(GpuJaggedCompactInput input, size_t, uint64_t row) {
    using Codec = CompactFpRowSource::Codec;
    if (input.count == 0U) return Fp::zero();
    uint32_t lo = 0U;
    uint32_t hi = input.count - 1U;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        if (input.segs[mid].end <= row) lo = mid + 1U;
        else hi = mid;
    }
    const auto& seg = input.segs[lo];
    if (row < seg.begin || row >= seg.end) return Fp::zero();
    const size_t i = static_cast<size_t>(row - seg.begin);
    switch (seg.codec) {
        case Codec::U8: return Fp::from_raw_unchecked(seg.bytes[i]);
        case Codec::U16: return Fp::from_raw_unchecked(dev_load_jagged_integer<uint16_t>(seg.bytes, i));
        case Codec::U32: return Fp::from_raw_unchecked(dev_load_jagged_integer<uint32_t>(seg.bytes, i));
        case Codec::I32_MOD_P:
            return Fp::from_raw_unchecked(dev_jagged_signed_to_raw(
                static_cast<int32_t>(dev_load_jagged_integer<uint32_t>(seg.bytes, i))));
        case Codec::FP64: return Fp::from_raw_unchecked(dev_load_jagged_integer<uint64_t>(seg.bytes, i));
        case Codec::PACKED_INT20_SIGNED:
            return Fp::from_raw_unchecked(dev_jagged_signed_to_raw(unpack_i24_3bytes(seg.bytes + 3U * i)));
        case Codec::PACKED_INT20_BIAS_LO16:
        case Codec::PACKED_INT20_BIAS_HI4: {
            const auto bias = static_cast<uint32_t>(unpack_i24_3bytes(seg.bytes + 3U * i) + (1 << 19));
            return Fp::from_raw_unchecked(seg.codec == Codec::PACKED_INT20_BIAS_LO16 ? bias & 0xffffU : bias >> 16);
        }
        case Codec::IMPLICIT_ZERO: return Fp::zero();
    }
    return Fp::zero();
}

__device__ __forceinline__ uint32_t dev_find_jagged_seg(const GpuJaggedSeg* __restrict__ segs,
                                                        uint32_t num_segs,
                                                        uint64_t g_idx) {
    uint32_t lo = 0U;
    uint32_t hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        if (segs[mid].end <= g_idx) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ ExtField dev_eval_jagged_w_hint(uint64_t g_idx,
                                                           uint32_t& seg_hint,
                                                           const GpuJaggedSeg* __restrict__ segs,
                                                           uint32_t num_segs,
                                                           const uint32_t* __restrict__ seg_terms,
                                                           const GpuJaggedActiveTerm* __restrict__ terms,
                                                           const ExtField* __restrict__ eq_slab) {
    while (seg_hint < num_segs && segs[seg_hint].end <= g_idx) {
        ++seg_hint;
    }
    if (seg_hint >= num_segs) return ExtField::zero();
    const GpuJaggedSeg seg = segs[seg_hint];
    if (g_idx < seg.start) return ExtField::zero();

    ExtField acc = ExtField::zero();
#pragma unroll 1
    for (uint32_t ti = seg.list_beg; ti < seg.list_end; ++ti) {
        const GpuJaggedActiveTerm& t = terms[seg_terms[ti]];
        const uint64_t u = g_idx - t.start_offset;
        if (t.is_2d == 0U) {
            const ExtField eh = eq_slab[t.eq_off1 + (u >> t.m_lo)];
            if (!eh.is_zero()) {
                acc += eh * eq_slab[t.eq_off0 + (u & t.lo_mask)];
            }
        } else {
            uint64_t row = 0ULL;
            uint64_t v = 0ULL;
            if (u <= 0xFFFFFFFFULL && t.row_len_2d <= 0xFFFFFFFFULL) {
                const uint32_t u32 = static_cast<uint32_t>(u);
                const uint32_t rl32 = static_cast<uint32_t>(t.row_len_2d);
                const uint32_t r32 = u32 / rl32;
                row = static_cast<uint64_t>(r32);
                v = static_cast<uint64_t>(u32 - r32 * rl32);
            } else {
                row = u / t.row_len_2d;
                v = u - row * t.row_len_2d;
            }
            const ExtField row_sc = eq_slab[t.eq_off0 + row];
            if (!row_sc.is_zero()) {
                acc += row_sc * (eq_slab[t.eq_off1 + (v & t.lo_mask)] * eq_slab[t.eq_off2 + (v >> t.m_lo)]);
            }
        }
    }
    return acc;
}

// Inline Kronecker Round-0 evaluator (eliminates 768 MiB d_chunk_w memset + scatter + re-read!)
template <typename Input>
__global__ __launch_bounds__(256) void jagged_sc_eval_fp_inline_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    size_t pair_count,
    const GpuJaggedSeg* __restrict__ segs,
    uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms,
    const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const uint64_t g0 = chunk_start + static_cast<uint64_t>(i0);
        const Fp d0 = dev_read_jagged_fp(input, i0, g0);
        const Fp d1 = (i1 < len) ? dev_read_jagged_fp(input, i1, g0 + 1ULL) : Fp::zero();
        uint32_t seg_hint = dev_find_jagged_seg(segs, num_segs, g0);

        // Single dev_eval_jagged_w_hint expansion + linear decomposition w2*d2 = w1*(2*d2) - w0*d2
        // so w0 is never held live across w1 (0 B stack frame / 0 B spills on sm_90a!).
#pragma unroll 1
        for (uint32_t b = 0U; b < 2U; ++b) {
            if (b == 1U && i1 >= len) break;
            const ExtField wb = dev_eval_jagged_w_hint(
                g0 + static_cast<uint64_t>(b), seg_hint, segs, num_segs, seg_terms, terms, eq_slab);
            if (!wb.is_zero()) {
                const Fp d2 = (d1 + d1) - d0;
                if (b == 0U) {
                    if (d0.v != 0ULL) acc0 += wb * d0;
                    if (d2.v != 0ULL) acc2 -= wb * d2;
                } else {
                    if (d1.v != 0ULL) acc1 += wb * d1;
                    const Fp two_d2 = d2 + d2;
                    if (two_d2.v != 0ULL) acc2 += wb * two_d2;
                }
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_accum_block_sums_kernel(
    const ExtField* __restrict__ block_out,
    unsigned num_blocks,
    ExtField* __restrict__ accum_3) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += blockDim.x) {
        a0 += block_out[3U * b + 0U];
        a1 += block_out[3U * b + 1U];
        a2 += block_out[3U * b + 2U];
    }

    a0 = dev_warp_reduce_ext(a0);
    a1 = dev_warp_reduce_ext(a1);
    a2 = dev_warp_reduce_ext(a2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, a0);
        dev_store_smem_ext(s_f1, warp, a1);
        dev_store_smem_ext(s_f2, warp, a2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            accum_3[0] += b0;
            accum_3[1] += b1;
            accum_3[2] += b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const Fp d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += w0 * d0;
        acc1 += w1 * d1;
        acc2 += w2 * d2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_out[i] = ExtField(d0) + gamma * (d1 - d0);
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

// Fused streamed Jagged evaluator with inline Kronecker weights.
template <typename Input>
__global__ __launch_bounds__(256) void jagged_sc_eval_folded_r_inline_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    size_t pair_count,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const GpuJaggedSeg* __restrict__ segs,
    uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms,
    const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ block_out) {
    extern __shared__ uint64_t s_w[];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    for (unsigned j = tid; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_w[j]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t p = gid; p < pair_count; p += stride) {
        const size_t base0 = (2ULL * p) << fold_bits;
        const size_t base1 = base0 + static_cast<size_t>(m);

        uint32_t seg_hint0 = dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base0));
        uint32_t seg_hint1 =
            (base1 < len) ? dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base1)) : num_segs;

        ExtField d0 = ExtField::zero();
        ExtField d1 = ExtField::zero();
        ExtField w0 = ExtField::zero();
        ExtField w1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx0, chunk_start + idx0);
                if (dv.v != 0ULL) d0 += ew * dv;
                const ExtField wv = dev_eval_jagged_w_hint(
                    chunk_start + static_cast<uint64_t>(idx0), seg_hint0, segs, num_segs, seg_terms, terms, eq_slab);
                if (!wv.is_zero()) w0 += ew * wv;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx1, chunk_start + idx1);
                if (dv.v != 0ULL) d1 += ew * dv;
                const ExtField wv = dev_eval_jagged_w_hint(
                    chunk_start + static_cast<uint64_t>(idx1), seg_hint1, segs, num_segs, seg_terms, terms, eq_slab);
                if (!wv.is_zero()) w1 += ew * wv;
            }
        }

        acc0 += d0 * w0;
        acc1 += d1 * w1;
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w2 = (w1 + w1) - w0;
        acc2 += d2 * w2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__device__ __forceinline__ ExtField dev_fold_jagged_w_pair(
    uint64_t row, bool has_right, ExtField gamma,
    const GpuJaggedSeg* __restrict__ segs, uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms, const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab) {
    uint32_t hint = dev_find_jagged_seg(segs, num_segs, row);
    ExtField left = ExtField::zero();
#pragma unroll 1
    for (uint32_t b = 0; b < 2U; ++b) {
        const ExtField w = b == 0U || has_right
            ? dev_eval_jagged_w_hint(row + b, hint, segs, num_segs, seg_terms, terms, eq_slab)
            : ExtField::zero();
        left = b == 0U ? w : left + gamma * (w - left);
    }
    return left;
}

// Inline Kronecker one-round fold, optionally evaluating the next polynomial.
template <bool DoNextEval, typename Input>
__global__ __launch_bounds__(256) void jagged_sc_fold1_eval_inline_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    size_t out_count,
    ExtField gamma,
    const GpuJaggedSeg* __restrict__ segs,
    uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms,
    const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;

    if constexpr (!DoNextEval) {
        // One thread per output lets the compact descriptors die before weight evaluation.
        if (gid >= out_count) return;
        const size_t i = 2ULL * gid;
        const uint64_t row = chunk_start + i;
        const bool has_right = i + 1ULL < len;
        {
            const Fp a = dev_read_jagged_fp(input, i, row);
            const Fp b = has_right ? dev_read_jagged_fp(input, i + 1ULL, row + 1ULL) : Fp::zero();
            d_out[gid] = ExtField(a) + gamma * (b - a);
        }
        w_out[gid] = dev_fold_jagged_w_pair(row, has_right, gamma, segs, num_segs, seg_terms, terms, eq_slab);
        return;
    }

    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t nxt_pairs = (out_count + 1ULL) >> 1;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t p = gid; p < nxt_pairs; p += stride) {
        const size_t q0 = 2ULL * p;
        const size_t q1 = q0 + 1ULL;
        const size_t i0 = 2ULL * q0;
        const size_t i1 = i0 + 1ULL;
        uint32_t seg_hint = dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(i0));

        const Fp df0 = dev_read_jagged_fp(input, i0, chunk_start + i0);
        const Fp df1 = (i1 < len) ? dev_read_jagged_fp(input, i1, chunk_start + i1) : Fp::zero();
        const ExtField wf0 = dev_eval_jagged_w_hint(
            chunk_start + static_cast<uint64_t>(i0), seg_hint, segs, num_segs, seg_terms, terms, eq_slab);
        const ExtField wf1 =
            (i1 < len)
                ? dev_eval_jagged_w_hint(
                      chunk_start + static_cast<uint64_t>(i1), seg_hint, segs, num_segs, seg_terms, terms, eq_slab)
                : ExtField::zero();
        const ExtField nd0 = ExtField(df0) + gamma * (df1 - df0);
        const ExtField nw0 = wf0 + gamma * (wf1 - wf0);
        d_out[q0] = nd0;
        w_out[q0] = nw0;

        ExtField nd1 = ExtField::zero();
        ExtField nw1 = ExtField::zero();
        if (q1 < out_count) {
            const size_t i2 = 2ULL * q1;
            const size_t i3 = i2 + 1ULL;
            const Fp df2 = dev_read_jagged_fp(input, i2, chunk_start + i2);
            const Fp df3 = (i3 < len) ? dev_read_jagged_fp(input, i3, chunk_start + i3) : Fp::zero();
            const ExtField wf2 = dev_eval_jagged_w_hint(
                chunk_start + static_cast<uint64_t>(i2), seg_hint, segs, num_segs, seg_terms, terms, eq_slab);
            const ExtField wf3 =
                (i3 < len)
                    ? dev_eval_jagged_w_hint(
                          chunk_start + static_cast<uint64_t>(i3), seg_hint, segs, num_segs, seg_terms, terms, eq_slab)
                    : ExtField::zero();
            nd1 = ExtField(df2) + gamma * (df3 - df2);
            nw1 = wf2 + gamma * (wf3 - wf2);
            d_out[q1] = nd1;
            w_out[q1] = nw1;
        }

        if constexpr (DoNextEval) {
            acc0 += nd0 * nw0;
            acc1 += nd1 * nw1;
            const ExtField nd2 = (nd1 + nd1) - nd0;
            const ExtField nw2 = (nw1 + nw1) - nw0;
            acc2 += nd2 * nw2;
        }
    }

    if constexpr (DoNextEval) {
        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            b2 = dev_warp_reduce_ext(b2);
            if (lane == 0U) {
                block_out[3U * blockIdx.x + 0U] = b0;
                block_out[3U * blockIdx.x + 1U] = b1;
                block_out[3U * blockIdx.x + 2U] = b2;
            }
        }
    }
}

// Inline Kronecker multi-round fold with optional next-round evaluation.
template <bool DoNextEval, typename Input>
__global__ __launch_bounds__(256) void jagged_sc_fold_r_eval_inline_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    size_t out_count,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const GpuJaggedSeg* __restrict__ segs,
    uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms,
    const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out,
    ExtField* __restrict__ block_out) {
    extern __shared__ uint64_t s_w[];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    for (unsigned j = tid; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_w[j]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t nxt_pairs = (out_count + 1ULL) >> 1;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t p = gid; p < nxt_pairs; p += stride) {
        const size_t q0 = 2ULL * p;
        const size_t q1 = q0 + 1ULL;
        const size_t base0 = q0 << fold_bits;
        const size_t base1 = q1 << fold_bits;
        const bool has_q1 = (q1 < out_count);

        uint32_t seg_hint0 = dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base0));
        uint32_t seg_hint1 =
            (has_q1 && base1 < len)
                ? dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base1))
                : num_segs;

        ExtField nd0 = ExtField::zero();
        ExtField nw0 = ExtField::zero();
        ExtField nd1 = ExtField::zero();
        ExtField nw1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx0, chunk_start + idx0);
                if (dv.v != 0ULL) nd0 += ew * dv;
                const ExtField wv = dev_eval_jagged_w_hint(
                    chunk_start + static_cast<uint64_t>(idx0), seg_hint0, segs, num_segs, seg_terms, terms, eq_slab);
                if (!wv.is_zero()) nw0 += ew * wv;
            }
            if (has_q1) {
                const size_t idx1 = base1 + static_cast<size_t>(j);
                if (idx1 < len) {
                    const Fp dv = dev_read_jagged_fp(input, idx1, chunk_start + idx1);
                    if (dv.v != 0ULL) nd1 += ew * dv;
                    const ExtField wv = dev_eval_jagged_w_hint(
                        chunk_start + static_cast<uint64_t>(idx1), seg_hint1, segs, num_segs, seg_terms, terms, eq_slab);
                    if (!wv.is_zero()) nw1 += ew * wv;
                }
            }
        }

        d_out[q0] = nd0;
        w_out[q0] = nw0;
        if (has_q1) {
            d_out[q1] = nd1;
            w_out[q1] = nw1;
        }
        if constexpr (DoNextEval) {
            acc0 += nd0 * nw0;
            acc1 += nd1 * nw1;
            const ExtField nd2 = (nd1 + nd1) - nd0;
            const ExtField nw2 = (nw1 + nw1) - nw0;
            acc2 += nd2 * nw2;
        }
    }

    if constexpr (DoNextEval) {
        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            b2 = dev_warp_reduce_ext(b2);
            if (lane == 0U) {
                block_out[3U * blockIdx.x + 0U] = b0;
                block_out[3U * blockIdx.x + 1U] = b1;
                block_out[3U * blockIdx.x + 2U] = b2;
            }
        }
    }
}

// Fused resident HBM3 fold + next-round evaluation (eliminates next-round HBM3 read pass!)
__global__ __launch_bounds__(256) void jagged_sc_fold_eval_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t out_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t nxt_pairs = (out_count + 1ULL) >> 1;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t p = gid; p < nxt_pairs; p += stride) {
        const size_t q0 = 2ULL * p;
        const size_t q1 = q0 + 1ULL;

        const size_t i0 = 2ULL * q0;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField nd0 = d0 + gamma * (d1 - d0);
        const ExtField nw0 = w0 + gamma * (w1 - w0);
        d_out[q0] = nd0;
        w_out[q0] = nw0;

        ExtField nd1 = ExtField::zero();
        ExtField nw1 = ExtField::zero();
        if (q1 < out_count) {
            const size_t i2 = 2ULL * q1;
            const size_t i3 = i2 + 1ULL;
            const ExtField d2 = d_ext[i2];
            const ExtField d3 = (i3 < len) ? d_ext[i3] : ExtField::zero();
            const ExtField w2 = w_ext[i2];
            const ExtField w3 = (i3 < len) ? w_ext[i3] : ExtField::zero();
            nd1 = d2 + gamma * (d3 - d2);
            nw1 = w2 + gamma * (w3 - w2);
            d_out[q1] = nd1;
            w_out[q1] = nw1;
        }

        acc0 += nd0 * nw0;
        acc1 += nd1 * nw1;
        const ExtField nd2 = (nd1 + nd1) - nd0;
        const ExtField nw2 = (nw1 + nw1) - nw0;
        acc2 += nd2 * nw2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += d0 * w0;
        acc1 += d1 * w1;
        acc2 += d2 * w2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        d_out[i] = d0 + gamma * (d1 - d0);
    }
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

}  // namespace

// ============================================================================
// Public Scratch Release, VRAM Query, and ScopedGpuTreeDataCache / SpanCache
// ============================================================================

void cuda_iop_release_device_scratch() noexcept {
    iop_ctx().release_device_scratch();
    cuda_release_compact_decode_scratch();
}

void cuda_iop_release_scratch() noexcept {
    iop_ctx().release_scratch();
    cuda_release_compact_decode_scratch();
}

uint64_t cuda_iop_effective_free_vram_bytes_with_reclaim(size_t reclaimable_bytes) noexcept {
    const auto& ctx = iop_ctx();
    const size_t reclaim = ctx.arena_in_use ? 0ULL : ctx.arena_cap;
    return static_cast<uint64_t>(cuda_query_free_vram_bytes_with_reclaim(reclaim + reclaimable_bytes));
}

uint64_t cuda_iop_effective_free_vram_bytes() noexcept {
    return cuda_iop_effective_free_vram_bytes_with_reclaim(0);
}

struct ScopedGpuTreeDataCache::Impl {
    std::vector<void*> dev_allocs;
    std::vector<const void*> external_ptrs;
};

ScopedGpuTreeDataCache::~ScopedGpuTreeDataCache() {
    release();
    delete impl_;
    impl_ = nullptr;
}

void ScopedGpuTreeDataCache::register_external_fp(std::span<const Fp> host_data, const Fp* dev_ptr) {
    if (host_data.empty() || dev_ptr == nullptr) return;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return;
    const size_t bytes = host_data.size() * sizeof(Fp);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(bytes)) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->external_ptrs.push_back(dev_ptr);
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + static_cast<uintptr_t>(bytes), reinterpret_cast<uintptr_t>(dev_ptr), sizeof(Fp)});
}

void ScopedGpuTreeDataCache::register_external_ext(std::span<const ExtField> host_data, const ExtField* dev_ptr) {
    if (host_data.empty() || dev_ptr == nullptr) return;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(ExtField))) return;
    const size_t bytes = host_data.size() * sizeof(ExtField);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(bytes)) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->external_ptrs.push_back(dev_ptr);
    ctx.cached_ranges.push_back(CachedRange{
        h_beg, h_beg + static_cast<uintptr_t>(bytes), reinterpret_cast<uintptr_t>(dev_ptr), sizeof(ExtField)});
}

bool ScopedGpuTreeDataCache::try_cache_fp(std::span<const Fp> host_data, uint64_t min_headroom_bytes) {
    if (host_data.empty()) return true;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return false;
    const size_t bytes = host_data.size() * sizeof(Fp);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(bytes)) return false;
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    uint64_t free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (free_b < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
        if (!ctx.arena_in_use && ctx.d_arena != nullptr &&
            cuda_iop_effective_free_vram_bytes() >= static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            ctx.release_device_scratch();
            free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        }
        if (free_b < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            return false;
        }
    }

    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    try {
        ctx.upload_host_to_dev(d_ptr, host_data.data(), bytes, /*sync_after=*/true);
    } catch (...) {
        (void)cudaFree(d_ptr);
        return false;
    }
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->dev_allocs.push_back(d_ptr);
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + static_cast<uintptr_t>(bytes), reinterpret_cast<uintptr_t>(d_ptr), sizeof(Fp)});
    return true;
}

bool ScopedGpuTreeDataCache::try_cache_ext(std::span<const ExtField> host_data, uint64_t min_headroom_bytes) {
    if (host_data.empty()) return true;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(ExtField))) return false;
    const size_t bytes = host_data.size() * sizeof(ExtField);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(bytes)) return false;
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    uint64_t free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (free_b < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
        if (!ctx.arena_in_use && ctx.d_arena != nullptr &&
            cuda_iop_effective_free_vram_bytes() >= static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            ctx.release_device_scratch();
            free_b = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        }
        if (free_b < static_cast<uint64_t>(bytes) + min_headroom_bytes) {
            return false;
        }
    }

    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    try {
        ctx.upload_host_to_dev(d_ptr, host_data.data(), bytes, /*sync_after=*/true);
    } catch (...) {
        (void)cudaFree(d_ptr);
        return false;
    }
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->dev_allocs.push_back(d_ptr);
    ctx.cached_ranges.push_back(CachedRange{
        h_beg, h_beg + static_cast<uintptr_t>(bytes), reinterpret_cast<uintptr_t>(d_ptr), sizeof(ExtField)});
    return true;
}

void ScopedGpuTreeDataCache::release() noexcept {
    if (impl_ == nullptr || (impl_->dev_allocs.empty() && impl_->external_ptrs.empty())) return;
    auto& ctx = iop_ctx();
    if (ctx.initialized) {
        if (ctx.copy_stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.copy_stream);
            ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        }
        if (ctx.stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.stream);
            ctx.clear_stage_pending_for_stream(ctx.stream);
        }
    }
    for (const void* p : impl_->external_ptrs) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(p);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
    }
    impl_->external_ptrs.clear();
    for (void* p : impl_->dev_allocs) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(p);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
        (void)cudaFree(p);
    }
    impl_->dev_allocs.clear();
}

struct ScopedGpuCompactFpCache::Impl {
    uint64_t owner_id = 0ULL;
    struct AllocEntry {
        void* dev_ptr = nullptr;
        uintptr_t host_begin = 0;
        uintptr_t host_end = 0;
        uint64_t vram_bytes = 0ULL;
    };
    std::vector<AllocEntry> entries;
};

ScopedGpuCompactFpCache::~ScopedGpuCompactFpCache() {
    release();
    delete impl_;
    impl_ = nullptr;
}

uint64_t ScopedGpuCompactFpCache::estimate_compact_bytes(std::span<const Fp> host_data) noexcept {
    std::array<uint8_t, 3> candidates{};
    uint32_t num_cand = 0U;
    if (!IopGpuContext::probe_compact_candidates(host_data, candidates, num_cand)) return 0ULL;
    const uint64_t elem_b = (candidates[0] == 3U) ? 2ULL : 1ULL;
    return static_cast<uint64_t>(host_data.size()) * elem_b;
}

bool ScopedGpuCompactFpCache::is_cached_fp(std::span<const Fp> host_data) const noexcept {
    if (host_data.empty()) return true;
    const auto& ctx = iop_ctx();
    if (ctx.lookup_cached_dev_ptr(host_data.data(), host_data.size()) != nullptr) {
        return true;
    }
    const void* existing_dev = nullptr;
    uint8_t existing_mode = 0U;
    return ctx.lookup_compact_dev_ptr(host_data.data(), host_data.size(), existing_dev, existing_mode);
}

uint64_t ScopedGpuCompactFpCache::owned_vram_bytes_for(std::span<const Fp> host_data) const noexcept {
    if (impl_ == nullptr || host_data.empty()) return 0ULL;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return 0ULL;
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    const size_t host_bytes = host_data.size() * sizeof(Fp);
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(host_bytes)) return 0ULL;
    const uintptr_t h_end = h_beg + static_cast<uintptr_t>(host_bytes);
    for (const auto& e : impl_->entries) {
        if (e.host_begin == h_beg && e.host_end == h_end) {
            return e.vram_bytes;
        }
    }
    return 0ULL;
}

bool ScopedGpuCompactFpCache::try_cache_compact_fp(std::span<const Fp> host_data, uint64_t min_headroom_bytes) {
    if (host_data.empty()) return true;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return false;
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    const size_t host_bytes = host_data.size() * sizeof(Fp);
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(host_bytes)) return false;
    const uintptr_t h_end = h_beg + static_cast<uintptr_t>(host_bytes);

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    if (ctx.lookup_cached_dev_ptr(host_data.data(), host_data.size()) != nullptr) {
        return true;
    }
    const void* existing_dev = nullptr;
    uint8_t existing_mode = 0U;
    if (ctx.lookup_compact_dev_ptr(host_data.data(), host_data.size(), existing_dev, existing_mode)) {
        return true;
    }

    void* d_ptr = nullptr;
    uint8_t mode = 0U;
    if (!ctx.try_compact_upload_fp(host_data, min_headroom_bytes, d_ptr, mode)) {
        return false;
    }
    if (impl_ == nullptr) {
        impl_ = new Impl();
        impl_->owner_id = ctx.next_compact_owner_id++;
    }

    // Do NOT evict/free existing compact sub-ranges here: entries owned by other ScopedGpuCompactFpCache
    // instances must never be disturbed, and owned entries must remain live until explicit release_span()
    // or destructor release() so active CudaLogUpGkrTree device pointers can never UAF.
    const uint64_t elem_b = (mode == 3U) ? 2ULL : 1ULL;
    const uint64_t alloc_b = static_cast<uint64_t>(host_data.size()) * elem_b;
    impl_->entries.push_back(Impl::AllocEntry{d_ptr, h_beg, h_end, alloc_b});
    ctx.compact_ranges.push_back(
        CompactCachedRange{h_beg, h_end, reinterpret_cast<uintptr_t>(d_ptr), mode, impl_->owner_id});
    return true;
}

bool ScopedGpuCompactFpCache::release_span(std::span<const Fp> host_data) noexcept {
    if (impl_ == nullptr || impl_->entries.empty() || host_data.empty()) return false;
    if (host_data.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return false;
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_data.data());
    const size_t host_bytes = host_data.size() * sizeof(Fp);
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(host_bytes)) return false;
    const uintptr_t h_end = h_beg + static_cast<uintptr_t>(host_bytes);

    auto it = std::find_if(impl_->entries.begin(), impl_->entries.end(),
                           [h_beg, h_end](const Impl::AllocEntry& e) {
                               return e.host_begin == h_beg && e.host_end == h_end;
                           });
    if (it == impl_->entries.end()) return false;

    auto& ctx = iop_ctx();
    if (ctx.initialized) {
        if (ctx.copy_stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.copy_stream);
            ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        }
        if (ctx.stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.stream);
            ctx.clear_stage_pending_for_stream(ctx.stream);
        }
    }
    const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(it->dev_ptr);
    const uint64_t oid = impl_->owner_id;
    ctx.compact_ranges.erase(
        std::remove_if(ctx.compact_ranges.begin(), ctx.compact_ranges.end(),
                       [dev_addr, oid](const CompactCachedRange& r) {
                           return r.dev_base == dev_addr && r.owner_id == oid;
                       }),
        ctx.compact_ranges.end());
    (void)cudaFree(it->dev_ptr);
    impl_->entries.erase(it);
    return true;
}

void ScopedGpuCompactFpCache::release() noexcept {
    if (impl_ == nullptr || impl_->entries.empty()) return;
    auto& ctx = iop_ctx();
    if (ctx.initialized) {
        if (ctx.copy_stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.copy_stream);
            ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        }
        if (ctx.stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.stream);
            ctx.clear_stage_pending_for_stream(ctx.stream);
        }
    }
    const uint64_t oid = impl_->owner_id;
    for (const auto& e : impl_->entries) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(e.dev_ptr);
        ctx.compact_ranges.erase(
            std::remove_if(ctx.compact_ranges.begin(), ctx.compact_ranges.end(),
                           [dev_addr, oid](const CompactCachedRange& r) {
                               return r.dev_base == dev_addr && r.owner_id == oid;
                           }),
            ctx.compact_ranges.end());
        (void)cudaFree(e.dev_ptr);
    }
    impl_->entries.clear();
}

// Backward-compatible ScopedGpuFpSpanCache wired directly into IopGpuContext::cached_ranges
ScopedGpuFpSpanCache::ScopedGpuFpSpanCache(std::span<const Fp> host_fp, const Fp* existing_dev_ptr) {
    if (host_fp.empty()) return;
    if (host_fp.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) return;
    const size_t bytes = host_fp.size() * sizeof(Fp);
    const uintptr_t h_beg = reinterpret_cast<uintptr_t>(host_fp.data());
    if (h_beg > UINTPTR_MAX - static_cast<uintptr_t>(bytes)) return;
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const Fp* dev_ptr = existing_dev_ptr;
    if (dev_ptr == nullptr) {
        if (host_fp.size() < (1ULL << 20)) return;
        const uint64_t headroom =
            (bytes >= (32ULL << 30)) ? (54ULL << 30) : ((bytes >= (1ULL << 30)) ? (32ULL << 30) : (2ULL << 30));
        if (cuda_iop_effective_free_vram_bytes() < static_cast<uint64_t>(bytes) + headroom) return;
        if (!ctx.arena_in_use && ctx.d_arena != nullptr) {
            if (static_cast<uint64_t>(cuda_query_free_vram_bytes()) < static_cast<uint64_t>(bytes) + headroom) {
                ctx.release_device_scratch();
            }
        }
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        owned_dev_ = static_cast<Fp*>(ptr);
        try {
            ctx.upload_host_to_dev(owned_dev_, host_fp.data(), bytes, /*sync_after=*/true);
        } catch (...) {
            (void)cudaFree(owned_dev_);
            owned_dev_ = nullptr;
            throw;
        }
        dev_ptr = owned_dev_;
    }
    ctx.cached_ranges.push_back(
        CachedRange{h_beg, h_beg + static_cast<uintptr_t>(bytes), reinterpret_cast<uintptr_t>(dev_ptr), sizeof(Fp)});
    slot_idx_ = static_cast<int>(reinterpret_cast<uintptr_t>(dev_ptr) & 0x7FFFFFFFU);
    // Keep dev_ptr stored in owned_dev_ only when owned; remember host_beg via release lookup on dev_ptr:
    if (owned_dev_ == nullptr) {
        // Store borrowed pointer tag safely inside active_ (remove by matching host_begin on release is handled via
        // ScopedGpuTreeDataCache in new callers; for borrowed ScopedGpuFpSpanCache we remove the last matching range).
        slot_idx_ = static_cast<int>(ctx.cached_ranges.size() - 1U);
    }
    active_ = true;
}

ScopedGpuFpSpanCache::~ScopedGpuFpSpanCache() {
    release();
}

void ScopedGpuFpSpanCache::release() noexcept {
    if (!active_) return;
    auto& ctx = iop_ctx();
    if (ctx.initialized) {
        if (ctx.copy_stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.copy_stream);
            ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        }
        if (ctx.stream != nullptr) {
            (void)cudaStreamSynchronize(ctx.stream);
            ctx.clear_stage_pending_for_stream(ctx.stream);
        }
    }
    if (owned_dev_ != nullptr) {
        const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(owned_dev_);
        ctx.cached_ranges.erase(
            std::remove_if(ctx.cached_ranges.begin(), ctx.cached_ranges.end(),
                           [dev_addr](const CachedRange& r) { return r.dev_base == dev_addr; }),
            ctx.cached_ranges.end());
        (void)cudaFree(owned_dev_);
        owned_dev_ = nullptr;
    } else if (slot_idx_ >= 0 && static_cast<size_t>(slot_idx_) < ctx.cached_ranges.size()) {
        ctx.cached_ranges.erase(ctx.cached_ranges.begin() + slot_idx_);
    }
    slot_idx_ = -1;
    active_ = false;
}

// ============================================================================
// Stateless CUDA IOP Entrypoints (Warp-Shuffle & GPU Final Reduction)
// ============================================================================

void cuda_fold_mle_ext(std::span<const ExtField> in_vals,
                       ExtField challenge,
                       std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_in(2 * cap, "malloc fold_ext in");
    DeviceBuf<ExtField> d_out(cap, "malloc fold_ext out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(ExtField), false);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        fold_mle_ext_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "fold_mle_ext_kernel");
        check_cuda(cudaMemcpyAsync(out_vals.data() + off, d_out.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fold_ext out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fold_ext");
    }
}

void cuda_lift_fold_mle_fp(std::span<const Fp> in_vals,
                           ExtField challenge,
                           std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<Fp> d_in(2 * cap, "malloc lift_fold in");
    DeviceBuf<ExtField> d_out(cap, "malloc lift_fold out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(Fp), false);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        lift_fold_mle_fp_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "lift_fold_mle_fp_kernel");
        check_cuda(cudaMemcpyAsync(out_vals.data() + off, d_out.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lift_fold out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lift_fold");
    }
}

void cuda_logup_gkr_reduce_layer(std::span<const ExtField> p_in,
                                 std::span<const ExtField> q_in,
                                 std::span<ExtField> p_out,
                                 std::span<ExtField> q_out) {
    const size_t half = p_out.size();
    ARCHZKP_CHECK(p_in.size() == 2 * half && q_in.size() == 2 * half && q_out.size() == half);
    if (half == 0) return;

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_pi(2 * cap, "malloc gkr d_pi");
    DeviceBuf<ExtField> d_qi(2 * cap, "malloc gkr d_qi");
    DeviceBuf<ExtField> d_po(cap, "malloc gkr d_po");
    DeviceBuf<ExtField> d_qo(cap, "malloc gkr d_qo");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        ctx.upload_host_to_dev(d_pi.get(), p_in.data() + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_pi.get() + take, p_in.data() + half + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_qi.get(), q_in.data() + off, take * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_qi.get() + take, q_in.data() + half + off, take * sizeof(ExtField), false);

        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<dim3(blocks), block, 0, ctx.stream>>>(
            d_pi.get(), d_qi.get(), take, d_po.get(), d_qo.get());
        check_cuda(cudaGetLastError(), "logup_gkr_reduce_layer_kernel");

        check_cuda(cudaMemcpyAsync(p_out.data() + off, d_po.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy p_out");
        check_cuda(cudaMemcpyAsync(q_out.data() + off, d_qo.get(), take * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy q_out");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_reduce");
    }
}

void cuda_logup_gkr_round_evals(std::span<const ExtField> p0,
                                std::span<const ExtField> q0,
                                std::span<const ExtField> p1,
                                std::span<const ExtField> q1,
                                std::span<const ExtField> eq_lo,
                                std::span<const ExtField> eq_hi,
                                ExtField lambda_k,
                                std::array<ExtField, 3>& evals_out) {
    const size_t n = p0.size();
    const size_t half = n >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(n >= 2 && (n & 1U) == 0U);
    ARCHZKP_CHECK(q0.size() == n && p1.size() == n && q1.size() == n);
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi));
    ARCHZKP_CHECK(half == n_lo * n_hi);

    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const uint32_t log2_n_lo = log2_exact_u64(n_lo);
    const size_t lo_mask = n_lo - 1ULL;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, kChunkHalf / n_lo));
    const size_t cap_half = hi_cap * n_lo;
    const size_t cap_n = 2 * cap_half;

    DeviceBuf<ExtField> d_p0(cap_n, "malloc d_p0");
    DeviceBuf<ExtField> d_q0(cap_n, "malloc d_q0");
    DeviceBuf<ExtField> d_p1(cap_n, "malloc d_p1");
    DeviceBuf<ExtField> d_q1(cap_n, "malloc d_q1");
    ctx.ensure_eq_bufs(n_lo, hi_cap);

    ctx.upload_host_to_dev(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField), false);
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};

    for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
        const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
        const size_t strip_half = hi_take * n_lo;
        const size_t strip_n = 2 * strip_half;
        const size_t elem_off = 2 * hi_off * n_lo;
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_half + 255ULL) / 256ULL));

        ctx.upload_host_to_dev(d_p0.get(), p0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q0.get(), q0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_p1.get(), p1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q1.get(), q1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, eq_hi.data() + hi_off, hi_take * sizeof(ExtField), false);

        logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
            d_p0.get(), d_q0.get(), d_p1.get(), d_q1.get(), ctx.d_eq_lo, ctx.d_eq_hi,
            lo_mask, log2_n_lo, strip_half, lambda_k, ctx.d_bout);
        check_cuda(cudaGetLastError(), "logup_gkr_round_evals_kernel");
        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "reduce_block_sums_ext_k_kernel<3>");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy round_evals out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync round_evals");

        evals_out[0] += ctx.h_scalar_out[0];
        evals_out[1] += ctx.h_scalar_out[1];
        evals_out[2] += ctx.h_scalar_out[2];
    }
}

// ============================================================================
// GPU-Resident + Multi-Round Streaming CudaZeroCheckSession (ell <= 36, 0 B spills)
// ============================================================================

namespace {

__global__ __launch_bounds__(256) void compact_row_dots_kernel(
    const Fp* data, size_t rows, size_t stride, const ExtField* weights, size_t cols, ExtField* dots) {
    const size_t row = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x & 31U;
    ExtField sum = ExtField::zero();
    for (size_t c = lane; c < cols; c += 32) sum += weights[c] * data[row * stride + c];
    sum = dev_warp_reduce_ext(sum);
    if (lane == 0) dots[row] = sum;
}

}  // namespace

bool cuda_compact_fp_row_dots(const CompactFpRowSource& source, size_t offset, size_t row_stride,
                              std::span<const ExtField> weights, std::span<ExtField> row_dots) {
    const size_t need = row_dots.size() * row_stride;
    const size_t bytes = need * sizeof(Fp) + weights.size_bytes() + row_dots.size_bytes();
    if (cuda_query_free_vram_bytes() < bytes + (128ULL << 20)) return false;
    DeviceBuf<Fp> data(need, "compact row projection data");
    DeviceBuf<ExtField> eq(weights.size(), "compact row projection weights");
    DeviceBuf<ExtField> dots(row_dots.size(), "compact row projection output");
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    DualStreamGuard guard{ctx};
    if (!cuda_decode_compact_fp_range(source, offset, need, data.get(), ctx.stream)) return false;
    ctx.upload_host_to_dev(eq.get(), weights.data(), weights.size_bytes(), false);
    compact_row_dots_kernel<<<(row_dots.size() + 7) / 8, 256, 0, ctx.stream>>>(
        data.get(), row_dots.size(), row_stride, eq.get(), weights.size(), dots.get());
    check_cuda(cudaGetLastError(), "compact row projection");
    check_cuda(cudaMemcpyAsync(row_dots.data(), dots.get(), row_dots.size_bytes(), cudaMemcpyDeviceToHost, ctx.stream),
               "compact row projection D2H");
    check_cuda(cudaStreamSynchronize(ctx.stream), "compact row projection finish");
    guard.active = false;
    return true;
}

void cuda_download_zerocheck_fp(std::span<const Fp> device_data, std::span<Fp> host_data) {
    ARCHZKP_CHECK(device_data.size() == host_data.size());
    check_cuda(cudaMemcpy(host_data.data(), device_data.data(), device_data.size_bytes(),
                          cudaMemcpyDeviceToHost), "download zerocheck plane");
}

struct CudaZeroCheckSession::Impl {
    static const Fp* device_fp(const GpuZeroCheckColInput& col, const IopGpuContext& ctx,
                               std::vector<std::shared_ptr<void>>* compact_device_owners = nullptr) {
        if (col.compact_fp.source != nullptr) {
            const size_t expected = size_t(1) << host_popcount_u64(col.bit_dep_mask);
            const auto& range = col.compact_fp;
            if (!valid_compact_range(range, expected)) return nullptr;
            auto read = range.source->lock_device_segments_in_range(range.elem_offset, range.elem_count);
            auto resident = resident_compact_fp(range, read);
            if (resident.mode != 0 || resident.count != expected) return nullptr;
            if (compact_device_owners != nullptr) {
                read.mark_cuda_work();
                compact_device_owners->push_back(std::move(resident.owner));
            }
            return static_cast<const Fp*>(resident.ptr);
        }
        if (!col.device_fp_data.empty()) return col.device_fp_data.data();
        return ctx.lookup_cached_dev_ptr(col.fp_data.data(), col.fp_data.size());
    }

    struct DevCol {
        uint64_t mask = 0ULL;
        size_t init_len = 0;
        size_t cur_len = 0;
        size_t strip_len = 0;
        uint32_t s_bits = 0U;
        uint32_t first_s_bit = 64U;
        bool is_fp = false;
        bool is_streamed_host = false;
        uint8_t cur_bank = 0U;  // 0 = init_fp_ptr / init_ext_ptr, 1 = buf_a, 2 = buf_b
        const Fp* host_fp_ptr = nullptr;
        CompactFpRange compact_fp{};
        const ExtField* host_ext_ptr = nullptr;
        const Fp* init_fp_ptr = nullptr;
        const ExtField* init_ext_ptr = nullptr;
        Fp* d_strip_raw_fp[2] = {nullptr, nullptr};
        ExtField* d_strip_raw_ext[2] = {nullptr, nullptr};
        ExtField* d_strip_fold = nullptr;
        ExtField* buf_a = nullptr;
        ExtField* buf_b = nullptr;
        uint64_t last_hi_idx[2] = {UINT64_MAX, UINT64_MAX};
        uint64_t last_fold_hi_idx = UINT64_MAX;

        void load_fp_strip(uint32_t slot, size_t offset, IopGpuContext& ctx, cudaStream_t stream) {
            if (compact_fp.source != nullptr) {
                ARCHZKP_CHECK(decode_projected_fp(compact_fp, offset, strip_len, d_strip_raw_fp[slot], ctx, stream));
            } else {
                ctx.upload_host_to_dev_on_stream(d_strip_raw_fp[slot], host_fp_ptr + offset,
                                                 strip_len * sizeof(Fp), stream, false);
            }
        }

        const ExtField* cur_ext_ptr() const noexcept {
            if (cur_bank == 1U) return buf_a;
            if (cur_bank == 2U) return buf_b;
            return init_ext_ptr;
        }
    };

    uint32_t ell = 0U;
    uint32_t degree = 1U;
    uint32_t stream_rounds = 0U;  // 0 = fully resident, 1..kMaxStreamRounds = strip-streamed early rounds
    uint32_t strip_bits = 0U;
    bool is_eq_mode = false;
    bool has_tau = false;
    bool prog_is_pure_fp = false;
    bool prog_is_horner_fp = false;
    uint32_t max_fp_sp = 8U;
    uint32_t prog_len = 0U;
    uint32_t fp_prog_len = 0U;
    uint32_t num_horner_weights = 0U;
    uint32_t factored_cols = 0U;
    uint32_t factored_linear = 0U;
    size_t factored_smem = 0ULL;
    ExtField factored_constant = ExtField::zero();
    std::array<ExtField, CudaZeroCheckSession::kMaxStreamRounds> saved_gammas{};

    std::vector<std::shared_ptr<void>> compact_device_owners;
    std::vector<DevCol> priv_cols;
    std::vector<DevCol> pub_cols;

    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* slab_base = nullptr;

    GpuZcColMeta* d_priv_meta = nullptr;
    GpuZcColMeta* d_pub_meta = nullptr;
    GpuPolyInst* d_prog = nullptr;
    GpuPolyInstFp* d_fp_prog = nullptr;
    ExtField* d_horner_weights = nullptr;
    uint8_t* d_factored_cols = nullptr;
    ZcFactoredTerm* d_factored_linear = nullptr;
    ZcFactoredTerm* d_factored_quadratic = nullptr;
    ZcFactoredTerm* d_factored_cubic = nullptr;
    ExtField* d_tau_local = nullptr;
    ExtField* d_col_fold_w = nullptr;  // (n_priv + n_pub) * 64 ExtFields for streamed multi-round folding

    std::vector<GpuZcColMeta> h_priv_meta;
    std::vector<GpuZcColMeta> h_pub_meta;

    ~Impl() {
        auto& ctx = iop_ctx();
        if (!compact_device_owners.empty()) {
            const DualStreamGuard sync{ctx};
        }
        ctx.release_arena(borrowed_arena);
    }

    static uint64_t strip_workspace_bytes(uint32_t S,
                                          uint32_t sb,
                                          std::span<const GpuZeroCheckColInput> priv,
                                          std::span<const GpuZeroCheckColInput> pub,
                                          const IopGpuContext& ctx) noexcept {
        const uint64_t low_s_mask = (1ULL << S) - 1ULL;
        const uint64_t low_sb_mask = (1ULL << sb) - 1ULL;
        uint64_t bytes = 0ULL;
        auto acc_strip = [&](const GpuZeroCheckColInput& c) {
            const uint64_t s_m = c.bit_dep_mask & low_s_mask;
            if (s_m == 0ULL) return;
            const uint64_t len = 1ULL << host_popcount_u64(c.bit_dep_mask & low_sb_mask);
            if (!c.is_gpu_eq_point) {
                const bool cached = c.is_fp ? device_fp(c, ctx) != nullptr
                    : ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) != nullptr;
                if (!cached) bytes += 2ULL * len * (c.is_fp ? sizeof(Fp) : sizeof(ExtField));
            }
            if (host_ctz_u64(s_m) + 1U < S) bytes += (len >> 1) * sizeof(ExtField);
        };
        for (const auto& c : priv) acc_strip(c);
        for (const auto& c : pub) acc_strip(c);
        return bytes;
    }

    static uint32_t choose_strip_bits(uint32_t ell_in,
                                      uint32_t S,
                                      std::span<const GpuZeroCheckColInput> priv,
                                      std::span<const GpuZeroCheckColInput> pub,
                                      bool force_small_strips,
                                      const IopGpuContext& ctx) noexcept {
        if (S == 0U) return ell_in;
        const uint32_t min_sb = std::min<uint32_t>(ell_in, std::max<uint32_t>(S + 1U, (ell_in + S) / 2U));
        if (force_small_strips && ell_in <= 16U) {
            return min_sb;
        }
        uint32_t sb = std::min<uint32_t>(ell_in, 22U);
        while (sb > min_sb && strip_workspace_bytes(S, sb, priv, pub, ctx) > (1024ULL << 20)) {
            --sb;
        }
        return sb;
    }

    static void build_col_eq_weights(uint64_t col_mask,
                                     uint32_t upto_r,
                                     const std::array<ExtField, CudaZeroCheckSession::kMaxStreamRounds>& gammas,
                                     ExtField* out64) noexcept {
        out64[0] = ExtField::one();
        size_t len = 1ULL;
        const ExtField one = ExtField::one();
        for (uint32_t j = 0U; j < upto_r; ++j) {
            if (((col_mask >> j) & 1ULL) == 0ULL) continue;
            const ExtField g = gammas[j];
            const ExtField om = one - g;
            for (size_t i = len; i > 0ULL; --i) {
                const ExtField v = out64[i - 1ULL];
                out64[i - 1ULL] = v * om;
                out64[len + (i - 1ULL)] = v * g;
            }
            len <<= 1U;
        }
    }

    void upload_all_col_fold_weights(uint32_t upto_r, IopGpuContext& ctx) {
        const size_t total_cols = priv_cols.size() + pub_cols.size();
        if (total_cols == 0ULL || upto_r == 0U) return;
        std::vector<ExtField> h_all(total_cols * 64ULL, ExtField::zero());
        for (size_t c = 0; c < priv_cols.size(); ++c) {
            if ((priv_cols[c].mask & ((1ULL << upto_r) - 1ULL)) != 0ULL) {
                build_col_eq_weights(priv_cols[c].mask, upto_r, saved_gammas, h_all.data() + c * 64ULL);
            }
        }
        for (size_t c = 0; c < pub_cols.size(); ++c) {
            if ((pub_cols[c].mask & ((1ULL << upto_r) - 1ULL)) != 0ULL) {
                build_col_eq_weights(pub_cols[c].mask, upto_r, saved_gammas,
                                     h_all.data() + (priv_cols.size() + c) * 64ULL);
            }
        }
        ctx.upload_host_to_dev(d_col_fold_w, h_all.data(), h_all.size() * sizeof(ExtField), false);
    }

    bool use_factored(bool all_cur_fp) const noexcept {
        return factored_cols != 0U && !(all_cur_fp && (prog_is_pure_fp || prog_is_horner_fp));
    }

    unsigned rpn_blocks(bool all_cur_fp, size_t pairs) const noexcept {
        const size_t per_block = use_factored(all_cur_fp) ? kZcFactoredPairs : 256U;
        return static_cast<unsigned>(std::min<size_t>(IopGpuContext::kMaxReduceBlocks,
                                                       (pairs + per_block - 1ULL) / per_block));
    }

    void launch_rpn_eval(bool all_cur_fp,
                         unsigned num_blocks,
                         const ExtField* d_elo,
                         const ExtField* d_ehi,
                         size_t lo_mask,
                         uint32_t log2_n_lo,
                         size_t dom_pairs,
                         IopGpuContext& ctx) {
        const uint32_t n_priv = static_cast<uint32_t>(priv_cols.size());
        const uint32_t n_pub = static_cast<uint32_t>(pub_cols.size());
        const ExtField* elo = is_eq_mode ? d_elo : nullptr;
        const ExtField* ehi = is_eq_mode ? d_ehi : nullptr;
        const size_t lm = is_eq_mode ? lo_mask : 0ULL;
        const uint32_t l2 = is_eq_mode ? log2_n_lo : 0U;

        if (all_cur_fp && prog_is_pure_fp) {
            if (max_fp_sp <= 6U) {
                if (is_eq_mode) {
                    if (degree == 1U) {
                        zc_rpn_eval_fp_vec_kernel<true, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    } else if (degree == 2U) {
                        zc_rpn_eval_fp_vec_kernel<true, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_vec_kernel<true, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    }
                } else {
                    if (degree == 1U) {
                        zc_rpn_eval_fp_vec_kernel<false, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    } else if (degree == 2U) {
                        zc_rpn_eval_fp_vec_kernel<false, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_vec_kernel<false, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    }
                }
                check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_vec_kernel");
            } else {
                if (is_eq_mode) {
                    zc_rpn_eval_fp_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        degree, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        degree, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                }
                check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_kernel");
            }
            return;
        }
        if (all_cur_fp && prog_is_horner_fp) {
            if (max_fp_sp <= 6U) {
                if (is_eq_mode) {
                    if (degree == 1U) {
                        zc_rpn_eval_fp_horner_vec_kernel<true, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    } else if (degree == 2U) {
                        zc_rpn_eval_fp_horner_vec_kernel<true, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_horner_vec_kernel<true, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                    }
                } else {
                    if (degree == 1U) {
                        zc_rpn_eval_fp_horner_vec_kernel<false, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    } else if (degree == 2U) {
                        zc_rpn_eval_fp_horner_vec_kernel<false, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    } else {
                        zc_rpn_eval_fp_horner_vec_kernel<false, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                            d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                            d_horner_weights, num_horner_weights, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                    }
                }
                check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_horner_vec_kernel");
            } else {
                if (is_eq_mode) {
                    zc_rpn_eval_fp_horner_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, degree, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_horner_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, degree, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
                }
                check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_horner_kernel");
            }
            return;
        }
        if (use_factored(all_cur_fp)) {
            auto launch = [&]<bool Eq, uint32_t Degree>() {
                zc_factored_ext_kernel<Eq, Degree><<<num_blocks, (Degree + 1U) * kZcFactoredPairs, factored_smem, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, d_factored_cols, factored_cols, d_factored_linear, factored_linear,
                    d_factored_quadratic, d_factored_cubic, factored_constant, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
            };
            if (is_eq_mode) {
                if (degree == 2U) launch.template operator()<true, 2U>();
                else launch.template operator()<true, 3U>();
            } else {
                if (degree == 2U) launch.template operator()<false, 2U>();
                else launch.template operator()<false, 3U>();
            }
            check_cuda(cudaGetLastError(), "zc factored extension evaluator");
            return;
        }
        if (is_eq_mode) {
            zc_rpn_eval_ext_kernel<true><<<num_blocks, 256, 0, ctx.stream>>>(
                d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                degree, elo, ehi, lm, l2, dom_pairs, ctx.d_bout);
        } else {
            zc_rpn_eval_ext_kernel<false><<<num_blocks, 256, 0, ctx.stream>>>(
                d_priv_meta, n_priv, d_pub_meta, n_pub, d_prog, prog_len,
                degree, nullptr, nullptr, 0ULL, 0U, dom_pairs, ctx.d_bout);
        }
        check_cuda(cudaGetLastError(), "zc_rpn_eval_ext_kernel");
    }

    void eval_round_impl(uint32_t r,
                         const ExtField* d_elo,
                         const ExtField* d_ehi,
                         size_t lo_mask,
                         uint32_t log2_n_lo,
                         std::array<ExtField, 4>& evals_out) {
        auto& ctx = iop_ctx();
        const uint32_t rem = ell - 1U - r;
        const size_t half_dom = size_t(1) << rem;

        // Streamed multi-round path for r < stream_rounds (2-slot async copy-stream H2D overlap!)
        if (stream_rounds > 0U && r < stream_rounds) {
            const uint32_t sb = strip_bits;
            const uint64_t sb_low_mask = (sb >= 64U) ? ~0ULL : ((1ULL << sb) - 1ULL);
            const uint64_t r_low_mask = (r > 0U) ? ((1ULL << r) - 1ULL) : 0ULL;
            const size_t num_strips = size_t(1) << (ell - sb);
            const size_t strip_pairs = size_t(1) << (sb - 1U - r);
            const size_t eq_hi_stride = is_eq_mode ? (strip_pairs >> log2_n_lo) : 0ULL;
            if (is_eq_mode) {
                ARCHZKP_CHECK(strip_pairs >= (size_t(1) << log2_n_lo));
            }

            if (r >= 1U) {
                upload_all_col_fold_weights(r, ctx);
            }
            bool any_streamed_host = false;
            bool all_cur_fp = (prog_is_pure_fp || prog_is_horner_fp);
            for (auto& col : priv_cols) {
                col.last_hi_idx[0] = UINT64_MAX;
                col.last_hi_idx[1] = UINT64_MAX;
                col.last_fold_hi_idx = UINT64_MAX;
                if (col.is_streamed_host) any_streamed_host = true;
                if (!col.is_fp || (col.mask & r_low_mask) != 0ULL) all_cur_fp = false;
            }
            for (auto& col : pub_cols) {
                col.last_hi_idx[0] = UINT64_MAX;
                col.last_hi_idx[1] = UINT64_MAX;
                col.last_fold_hi_idx = UINT64_MAX;
                if (col.is_streamed_host) any_streamed_host = true;
                if (!col.is_fp || (col.mask & r_low_mask) != 0ULL) all_cur_fp = false;
            }

            check_cuda(cudaMemsetAsync(ctx.d_acc4, 0, 4ULL * sizeof(ExtField), ctx.stream), "memset zc d_acc4");

            const unsigned num_blocks = rpn_blocks(all_cur_fp, strip_pairs);

            auto prefetch_h2d_for_strip = [&](size_t hi, uint32_t slot, cudaStream_t copy_st) {
                auto do_vec = [&](std::vector<DevCol>& cols) {
                    for (auto& col : cols) {
                        if (!col.is_streamed_host) continue;
                        const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                        const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                        if (c_hi_idx == col.last_hi_idx[slot]) continue;
                        const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;
                        if (col.is_fp) {
                            col.load_fp_strip(slot, raw_off, ctx, copy_st);
                        } else {
                            ctx.upload_host_to_dev_on_stream(
                                col.d_strip_raw_ext[slot], col.host_ext_ptr + raw_off,
                                col.strip_len * sizeof(ExtField), copy_st, false);
                        }
                        col.last_hi_idx[slot] = c_hi_idx;
                    }
                };
                do_vec(priv_cols);
                do_vec(pub_cols);
            };

            auto prep_compute_cols = [&](std::vector<DevCol>& cols,
                                         size_t col_w_base,
                                         std::vector<GpuZcColMeta>& h_meta,
                                         GpuZcColMeta* d_meta,
                                         size_t hi,
                                         uint32_t slot) {
                if (cols.empty()) return;
                for (size_t c = 0; c < cols.size(); ++c) {
                    auto& col = cols[c];
                    const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                    const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                    const uint32_t r_bits = host_popcount_u64(col.mask & r_low_mask);
                    const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;

                    const Fp* raw_fp = nullptr;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        raw_fp = col.is_fp ? col.d_strip_raw_fp[slot] : nullptr;
                        raw_ext = col.is_fp ? nullptr : col.d_strip_raw_ext[slot];
                    } else {
                        raw_fp = col.is_fp ? (col.init_fp_ptr + raw_off) : nullptr;
                        raw_ext = col.is_fp ? nullptr : (col.init_ext_ptr + raw_off);
                    }

                    const uint64_t m_cur_strip = (col.mask & sb_low_mask) >> r;
                    h_meta[c].desc = make_bit_run_desc(m_cur_strip >> 1U, sb - 1U - r);
                    h_meta[c].has_lsb = ((m_cur_strip & 1ULL) != 0ULL) ? 1U : 0U;

                    if (r_bits == 0U) {
                        h_meta[c].is_fp = col.is_fp ? 1U : 0U;
                        h_meta[c].fp_ptr = raw_fp;
                        h_meta[c].ext_ptr = raw_ext;
                    } else {
                        if (c_hi_idx != col.last_fold_hi_idx) {
                            const size_t out_len = col.strip_len >> r_bits;
                            const unsigned fblocks = static_cast<unsigned>(
                                std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                            const ExtField* d_w = d_col_fold_w + (col_w_base + c) * 64ULL;
                            if (col.is_fp) {
                                zc_fold_multi_fp_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                    raw_fp, out_len, r_bits, d_w, col.d_strip_fold);
                                check_cuda(cudaGetLastError(), "zc_fold_multi_fp_kernel");
                            } else {
                                zc_fold_multi_ext_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                    raw_ext, out_len, r_bits, d_w, col.d_strip_fold);
                                check_cuda(cudaGetLastError(), "zc_fold_multi_ext_kernel");
                            }
                            col.last_fold_hi_idx = c_hi_idx;
                        }
                        h_meta[c].is_fp = 0U;
                        h_meta[c].fp_ptr = nullptr;
                        h_meta[c].ext_ptr = col.d_strip_fold;
                    }
                }
                check_cuda(cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta),
                                           cudaMemcpyHostToDevice, ctx.stream),
                           "memcpy zc stream d_meta");
            };

            if (!any_streamed_host || num_strips <= 1ULL) {
                for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                    if (any_streamed_host) {
                        prefetch_h2d_for_strip(hi, 0U, ctx.stream);
                    }
                    prep_compute_cols(priv_cols, 0ULL, h_priv_meta, d_priv_meta, hi, 0U);
                    prep_compute_cols(pub_cols, priv_cols.size(), h_pub_meta, d_pub_meta, hi, 0U);
                    const ExtField* d_ehi_strip = is_eq_mode ? (d_ehi + hi * eq_hi_stride) : nullptr;
                    launch_rpn_eval(all_cur_fp, num_blocks, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx);
                    zc_accum_block_sums_ext_k4_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc4);
                    check_cuda(cudaGetLastError(), "zc_accum_block_sums_ext_k4_kernel");
                }
            } else {
                check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "zc eval rec init comp0");
                check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "zc eval rec init comp1");
                DualStreamGuard ds_guard{ctx};

                check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U), "zc eval wait init comp0");
                prefetch_h2d_for_strip(0ULL, 0U, ctx.copy_stream);
                check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "zc eval rec h2d0");

                for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                    const uint32_t cur = static_cast<uint32_t>(hi & 1ULL);
                    const uint32_t nxt = cur ^ 1U;
                    check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "zc eval wait h2d");
                    prep_compute_cols(priv_cols, 0ULL, h_priv_meta, d_priv_meta, hi, cur);
                    prep_compute_cols(pub_cols, priv_cols.size(), h_pub_meta, d_pub_meta, hi, cur);
                    const ExtField* d_ehi_strip = is_eq_mode ? (d_ehi + hi * eq_hi_stride) : nullptr;
                    launch_rpn_eval(all_cur_fp, num_blocks, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx);
                    check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "zc eval rec comp");
                    zc_accum_block_sums_ext_k4_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc4);
                    check_cuda(cudaGetLastError(), "zc_accum_block_sums_ext_k4_kernel");

                    if (hi + 1ULL < num_strips) {
                        check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U), "zc eval wait comp");
                        prefetch_h2d_for_strip(hi + 1ULL, nxt, ctx.copy_stream);
                        check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "zc eval rec h2d");
                    }
                }
                ds_guard.active = false;
            }

            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc4, 4ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc stream acc4");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc stream eval_round");

            evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
            for (uint32_t k = 0U; k <= degree; ++k) {
                evals_out[k] = ctx.h_scalar_out[k];
            }
            return;
        }

        bool all_cur_fp = (prog_is_pure_fp || prog_is_horner_fp);
        auto fill_meta = [&](const std::vector<DevCol>& cols, std::vector<GpuZcColMeta>& h_meta, GpuZcColMeta* d_meta) {
            if (cols.empty()) return;
            for (size_t c = 0; c < cols.size(); ++c) {
                const uint64_t m_cur = cols[c].mask >> r;
                const uint64_t m_shift = m_cur >> 1U;
                h_meta[c].desc = make_bit_run_desc(m_shift, rem);
                h_meta[c].fp_ptr = cols[c].is_fp ? cols[c].init_fp_ptr : nullptr;
                h_meta[c].ext_ptr = cols[c].is_fp ? nullptr : cols[c].cur_ext_ptr();
                h_meta[c].is_fp = cols[c].is_fp ? 1U : 0U;
                h_meta[c].has_lsb = ((m_cur & 1ULL) != 0ULL) ? 1U : 0U;
                if (!cols[c].is_fp) all_cur_fp = false;
            }
            check_cuda(cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy zc d_meta");
        };
        fill_meta(priv_cols, h_priv_meta, d_priv_meta);
        fill_meta(pub_cols, h_pub_meta, d_pub_meta);

        const unsigned num_blocks = rpn_blocks(all_cur_fp, half_dom);

        launch_rpn_eval(all_cur_fp, num_blocks, d_elo, d_ehi, lo_mask, log2_n_lo, half_dom, ctx);

        reduce_block_sums_ext_k_kernel<4><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "zc reduce_block_sums_ext_k_kernel<4>");
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 4ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy zc out4");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc eval_round");

        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (uint32_t k = 0U; k <= degree; ++k) {
            evals_out[k] = ctx.h_scalar_out[k];
        }
    }
};

uint64_t CudaZeroCheckSession::estimate_vram_bytes_for_stream_rounds(
    uint32_t ell,
    std::span<const GpuZeroCheckColInput> priv_cols,
    std::span<const GpuZeroCheckColInput> pub_cols,
    uint32_t stream_rounds) noexcept {
    if (ell == 0U || ell > 37U) return ~0ULL;
    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    if (stream_rounds > max_s) return ~0ULL;

    const auto& ctx = iop_ctx();
    const uint32_t sb = Impl::choose_strip_bits(ell, stream_rounds, priv_cols, pub_cols, false, ctx);
    const uint64_t low_s_mask = (stream_rounds > 0U) ? ((1ULL << stream_rounds) - 1ULL) : 0ULL;

    uint64_t total = (ell >= 28U) ? (512ULL << 20) : (256ULL << 20);
    if (stream_rounds > 0U) {
        total += (priv_cols.size() + pub_cols.size()) * 64ULL * sizeof(ExtField) + 4096ULL;
        total += Impl::strip_workspace_bytes(stream_rounds, sb, priv_cols, pub_cols, ctx);
    }

    auto acc_col = [&](const GpuZeroCheckColInput& c) {
        const uint64_t sz = 1ULL << host_popcount_u64(c.bit_dep_mask);
        const uint64_t s_m = c.bit_dep_mask & low_s_mask;
        const uint32_t s_bits = host_popcount_u64(s_m);
        bool cached = false;
        if (!c.is_gpu_eq_point) {
            if (c.is_fp) {
                cached = (Impl::device_fp(c, ctx) != nullptr);
            } else {
                cached = (ctx.lookup_cached_dev_ptr(c.ext_data.data(), c.ext_data.size()) != nullptr);
            }
        }
        const bool streamed_host = (stream_rounds > 0U && s_bits > 0U && !c.is_gpu_eq_point && !cached);

        if (c.is_gpu_eq_point) {
            total += 24ULL * sz;
        } else if (!cached && !streamed_host) {
            total += (c.is_fp ? 8ULL : 24ULL) * sz;
        }

        if (s_bits > 0U) {
            const uint64_t after_s = sz >> s_bits;
            total += 24ULL * after_s;
            if (after_s >= 2ULL) total += 24ULL * (after_s >> 1);
        } else {
            if (sz >= 2ULL) total += 24ULL * (sz >> 1);
            if (sz >= 4ULL) total += 24ULL * (sz >> 2);
        }

        total += 2048ULL;
    };
    for (const auto& c : priv_cols) acc_col(c);
    for (const auto& c : pub_cols) acc_col(c);

    if (ell > 0U && ell <= 37U) {
        const uint32_t rem0 = ell - 1U;
        const uint32_t m_hi = rem0 - (rem0 / 2U);
        total += 48ULL * (1ULL << m_hi);
    }
    return total;
}

uint64_t CudaZeroCheckSession::estimate_vram_bytes(uint32_t ell,
                                                   std::span<const GpuZeroCheckColInput> priv_cols,
                                                   std::span<const GpuZeroCheckColInput> pub_cols) noexcept {
    return estimate_vram_bytes_for_stream_rounds(ell, priv_cols, pub_cols, 0U);
}

uint32_t CudaZeroCheckSession::select_stream_rounds(uint32_t ell,
                                                    std::span<const GpuZeroCheckColInput> priv_cols,
                                                    std::span<const GpuZeroCheckColInput> pub_cols,
                                                    uint64_t avail_vram_bytes) noexcept {
    if (ell == 0U || ell > 37U) return UINT32_MAX;
    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    for (uint32_t s = 0U; s <= max_s; ++s) {
        if (estimate_vram_bytes_for_stream_rounds(ell, priv_cols, pub_cols, s) <= avail_vram_bytes) {
            return s;
        }
    }
    return UINT32_MAX;
}

CudaZeroCheckSession::CudaZeroCheckSession(uint32_t ell,
                                           uint32_t degree,
                                           bool is_eq_mode,
                                           std::span<const GpuZeroCheckColInput> priv_cols,
                                           std::span<const GpuZeroCheckColInput> pub_cols,
                                           std::span<const GpuPolyInst> prog,
                                           std::span<const ExtField> tau,
                                           uint32_t forced_stream_rounds)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(ell >= 1U && ell <= 37U && degree >= 1U && degree <= 3U);
    ARCHZKP_CHECK(priv_cols.size() <= kMaxPrivCols && pub_cols.size() <= kMaxPubCols);
    ARCHZKP_CHECK(!prog.empty() && prog.size() <= kMaxProgLen);
    ARCHZKP_CHECK(validate_gpu_poly_prog(prog, priv_cols.size(), pub_cols.size()));

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    const uint32_t max_s = (ell >= 2U) ? std::min<uint32_t>(ell - 1U, kMaxStreamRounds) : 0U;
    uint32_t eff_s = 0U;
    bool force_small_strips = false;
    if (forced_stream_rounds == UINT32_MAX) {
        const uint32_t auto_s = select_stream_rounds(ell, priv_cols, pub_cols, cuda_iop_effective_free_vram_bytes());
        ARCHZKP_CHECK(auto_s != UINT32_MAX);
        eff_s = auto_s;
    } else {
        eff_s = std::min(forced_stream_rounds, max_s);
        force_small_strips = (eff_s > 0U);
    }

    impl_->ell = ell;
    impl_->degree = degree;
    impl_->stream_rounds = eff_s;
    impl_->strip_bits = Impl::choose_strip_bits(ell, eff_s, priv_cols, pub_cols, force_small_strips, ctx);
    const uint32_t widest = std::min(ell, 25U);
    if (eff_s > 0U && (!force_small_strips || ell > 16U) && impl_->strip_bits < widest) {
        const uint64_t avail = cuda_iop_effective_free_vram_bytes();
        const uint64_t default_bytes = estimate_vram_bytes_for_stream_rounds(ell, priv_cols, pub_cols, eff_s);
        const uint64_t fixed_bytes = default_bytes -
            Impl::strip_workspace_bytes(eff_s, impl_->strip_bits, priv_cols, pub_cols, ctx);
        for (uint32_t sb = widest; sb > impl_->strip_bits; --sb) {
            if (fixed_bytes + Impl::strip_workspace_bytes(eff_s, sb, priv_cols, pub_cols, ctx) <= avail) {
                impl_->strip_bits = sb;
                break;
            }
        }
    }
    impl_->is_eq_mode = is_eq_mode;
    impl_->prog_len = static_cast<uint32_t>(prog.size());

    std::vector<GpuPolyInstFp> h_fp_prog;
    std::vector<ExtField> h_horner_weights;
    compile_fp_rpn_variants(prog, impl_->prog_is_pure_fp, impl_->prog_is_horner_fp, impl_->max_fp_sp,
                            h_fp_prog, h_horner_weights);
    impl_->fp_prog_len = static_cast<uint32_t>(h_fp_prog.size());
    impl_->num_horner_weights = static_cast<uint32_t>(h_horner_weights.size());

    auto factored = compile_zc_factored(prog, degree, static_cast<uint32_t>(priv_cols.size()));
    if (!factored.columns.empty()) {
        const size_t planes = factored.columns.size() * (degree + 1U) + (is_eq_mode ? 1U : 0U);
        const size_t bytes = planes * kZcFactoredPairs * sizeof(ExtField);
        const bool shared_ok = is_eq_mode
            ? (degree == 2U ? zc_factored_set_smem<true, 2U>(bytes) : zc_factored_set_smem<true, 3U>(bytes))
            : (degree == 2U ? zc_factored_set_smem<false, 2U>(bytes) : zc_factored_set_smem<false, 3U>(bytes));
        if (shared_ok) {
            impl_->factored_smem = bytes;
            impl_->factored_cols = static_cast<uint32_t>(factored.columns.size());
            impl_->factored_linear = static_cast<uint32_t>(factored.linear.size());
            impl_->factored_constant = factored.constant;
        } else {
            factored = {};
        }
    }

    size_t slab_off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t off = align_up_256(slab_off);
        slab_off = off + bytes;
        return off;
    };

    const size_t off_priv_meta = priv_cols.empty() ? 0 : reserve(priv_cols.size() * sizeof(GpuZcColMeta));
    const size_t off_pub_meta = pub_cols.empty() ? 0 : reserve(pub_cols.size() * sizeof(GpuZcColMeta));
    const size_t off_prog = reserve(prog.size() * sizeof(GpuPolyInst));
    const size_t off_fp_prog = h_fp_prog.empty() ? 0 : reserve(h_fp_prog.size() * sizeof(GpuPolyInstFp));
    const size_t off_weights = h_horner_weights.empty() ? 0 : reserve(h_horner_weights.size() * sizeof(ExtField));
    const size_t off_factored_cols = factored.columns.empty() ? 0 : reserve(factored.columns.size());
    auto reserve_terms = [&](const std::vector<ZcFactoredTerm>& terms) {
        return terms.empty() ? size_t{0} : reserve(terms.size() * sizeof(ZcFactoredTerm));
    };
    const size_t off_factored_linear = reserve_terms(factored.linear);
    const size_t off_factored_quadratic = reserve_terms(factored.quadratic);
    const size_t off_factored_cubic = reserve_terms(factored.cubic);
    const size_t off_tau = tau.empty() ? 0 : reserve(tau.size() * sizeof(ExtField));
    const size_t off_col_fold_w =
        (eff_s > 0U && (!priv_cols.empty() || !pub_cols.empty()))
            ? reserve((priv_cols.size() + pub_cols.size()) * 64ULL * sizeof(ExtField))
            : 0ULL;

    const uint64_t low_s_mask = (eff_s > 0U) ? ((1ULL << eff_s) - 1ULL) : 0ULL;
    const uint64_t low_sb_mask = (impl_->strip_bits >= 64U) ? ~0ULL : ((1ULL << impl_->strip_bits) - 1ULL);

    struct ColPlan {
        bool is_cached = false;
        bool is_gpu_eq = false;
        bool is_streamed_host = false;
        uint32_t s_bits = 0U;
        uint32_t first_s_bit = 64U;
        size_t strip_len = 0ULL;
        size_t off_init = 0;
        size_t off_pt = 0;
        size_t off_strip_raw[2] = {0, 0};
        size_t off_strip_fold = 0;
        size_t off_buf_a = 0;
        size_t off_buf_b = 0;
        bool has_strip_fold = false;
        bool has_buf_a = false;
        bool has_buf_b = false;
        const Fp* cached_fp = nullptr;
        const ExtField* cached_ext = nullptr;
        size_t expected = 0;
    };
    using CompactKey = std::tuple<uintptr_t, size_t, size_t, size_t, size_t, size_t>;
    const auto compact_key = [](const CompactFpRange& range, size_t expected) -> CompactKey {
        return {reinterpret_cast<uintptr_t>(range.source), range.elem_offset, range.elem_count,
                range.row_elems, range.row_stride, expected};
    };
    std::map<CompactKey, size_t> compact_offsets;
    auto plan_cols = [&](std::span<const GpuZeroCheckColInput> src, std::vector<ColPlan>& out_plans) {
        out_plans.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& cp = out_plans[c];
            cp.expected = size_t(1) << host_popcount_u64(src[c].bit_dep_mask);
            const uint64_t s_m = src[c].bit_dep_mask & low_s_mask;
            cp.s_bits = host_popcount_u64(s_m);
            cp.first_s_bit = (cp.s_bits > 0U) ? host_ctz_u64(s_m) : 64U;
            cp.strip_len = (eff_s > 0U) ? (size_t(1) << host_popcount_u64(src[c].bit_dep_mask & low_sb_mask)) : cp.expected;

            if (src[c].is_gpu_eq_point) {
                ARCHZKP_CHECK(src[c].eq_target_point.size() == host_popcount_u64(src[c].bit_dep_mask));
                cp.is_gpu_eq = true;
                cp.off_init = reserve(cp.expected * sizeof(ExtField));
                if (!src[c].eq_target_point.empty()) {
                    cp.off_pt = reserve(src[c].eq_target_point.size() * sizeof(ExtField));
                }
            } else if (src[c].is_fp) {
                if (src[c].compact_fp.source != nullptr) {
                    ARCHZKP_CHECK(src[c].fp_data.empty() && src[c].device_fp_data.empty() &&
                                  valid_compact_range(src[c].compact_fp, cp.expected));
                } else if (src[c].device_fp_data.empty()) {
                    ARCHZKP_CHECK(src[c].fp_data.size() == cp.expected);
                } else {
                    ARCHZKP_CHECK(src[c].fp_data.empty() && src[c].device_fp_data.size() == cp.expected);
                }
                cp.cached_fp = Impl::device_fp(src[c], ctx, &impl_->compact_device_owners);
                if (cp.cached_fp != nullptr) {
                    cp.is_cached = true;
                } else if (eff_s > 0U && cp.s_bits > 0U) {
                    cp.is_streamed_host = true;
                    cp.off_strip_raw[0] = reserve(cp.strip_len * sizeof(Fp));
                    cp.off_strip_raw[1] = reserve(cp.strip_len * sizeof(Fp));
                } else if (src[c].compact_fp.source != nullptr) {
                    auto [it, inserted] = compact_offsets.try_emplace(compact_key(src[c].compact_fp, cp.expected));
                    if (inserted) it->second = reserve(cp.expected * sizeof(Fp));
                    cp.off_init = it->second;
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(Fp));
                }
            } else {
                ARCHZKP_CHECK(src[c].ext_data.size() == cp.expected);
                cp.cached_ext = ctx.lookup_cached_dev_ptr(src[c].ext_data.data(), cp.expected);
                if (cp.cached_ext != nullptr) {
                    cp.is_cached = true;
                } else if (eff_s > 0U && cp.s_bits > 0U) {
                    cp.is_streamed_host = true;
                    cp.off_strip_raw[0] = reserve(cp.strip_len * sizeof(ExtField));
                    cp.off_strip_raw[1] = reserve(cp.strip_len * sizeof(ExtField));
                } else {
                    cp.off_init = reserve(cp.expected * sizeof(ExtField));
                }
            }

            if (eff_s >= 2U && cp.s_bits > 0U && cp.first_s_bit + 1U < eff_s) {
                cp.has_strip_fold = true;
                cp.off_strip_fold = reserve((cp.strip_len >> 1) * sizeof(ExtField));
            }

            if (cp.s_bits > 0U) {
                const size_t after_s = cp.expected >> cp.s_bits;
                cp.has_buf_a = true;
                cp.off_buf_a = reserve(after_s * sizeof(ExtField));
                if (after_s >= 2ULL) {
                    cp.has_buf_b = true;
                    cp.off_buf_b = reserve((after_s >> 1) * sizeof(ExtField));
                }
            } else {
                if (cp.expected >= 2ULL) {
                    cp.has_buf_a = true;
                    cp.off_buf_a = reserve((cp.expected >> 1) * sizeof(ExtField));
                }
                if (cp.expected >= 4ULL) {
                    cp.has_buf_b = true;
                    cp.off_buf_b = reserve((cp.expected >> 2) * sizeof(ExtField));
                }
            }
        }
    };

    std::vector<ColPlan> priv_plans, pub_plans;
    plan_cols(priv_cols, priv_plans);
    plan_cols(pub_cols, pub_plans);

    const uint64_t reserve_bytes = (ell >= 28U) ? (512ULL << 20) : (256ULL << 20);
    const size_t gran = IopGpuContext::kArenaGranularity;
    const size_t rounded_slab = ((slab_off + gran - 1) / gran) * gran;
    if (!ctx.arena_in_use && ctx.arena_cap > rounded_slab &&
        cuda_query_free_vram_bytes() < reserve_bytes) {
        ctx.release_device_scratch();
    }
    impl_->slab_base = ctx.acquire_arena(slab_off, impl_->owned_arena, impl_->borrowed_arena);
    uint8_t* base = impl_->slab_base;

    impl_->d_priv_meta = priv_cols.empty() ? nullptr : reinterpret_cast<GpuZcColMeta*>(base + off_priv_meta);
    impl_->d_pub_meta = pub_cols.empty() ? nullptr : reinterpret_cast<GpuZcColMeta*>(base + off_pub_meta);
    impl_->d_prog = reinterpret_cast<GpuPolyInst*>(base + off_prog);
    impl_->d_fp_prog = h_fp_prog.empty() ? nullptr : reinterpret_cast<GpuPolyInstFp*>(base + off_fp_prog);
    impl_->d_horner_weights = h_horner_weights.empty() ? nullptr : reinterpret_cast<ExtField*>(base + off_weights);
    impl_->d_tau_local = tau.empty() ? nullptr : reinterpret_cast<ExtField*>(base + off_tau);
    impl_->d_col_fold_w =
        (eff_s > 0U && (!priv_cols.empty() || !pub_cols.empty()))
            ? reinterpret_cast<ExtField*>(base + off_col_fold_w)
            : nullptr;
    impl_->has_tau = !tau.empty();

    check_cuda(cudaMemcpyAsync(impl_->d_prog, prog.data(), prog.size() * sizeof(GpuPolyInst),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy zc d_prog");
    if (!h_fp_prog.empty()) {
        check_cuda(cudaMemcpyAsync(impl_->d_fp_prog, h_fp_prog.data(), h_fp_prog.size() * sizeof(GpuPolyInstFp),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_fp_prog");
    }
    if (!h_horner_weights.empty()) {
        check_cuda(cudaMemcpyAsync(impl_->d_horner_weights, h_horner_weights.data(),
                                   h_horner_weights.size() * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_horner_weights");
    }
    if (!factored.columns.empty()) {
        impl_->d_factored_cols = base + off_factored_cols;
        ctx.upload_host_to_dev(impl_->d_factored_cols, factored.columns.data(), factored.columns.size(), false);
        auto upload_terms = [&](size_t offset, const std::vector<ZcFactoredTerm>& terms) -> ZcFactoredTerm* {
            if (terms.empty()) return nullptr;
            auto* dst = reinterpret_cast<ZcFactoredTerm*>(base + offset);
            ctx.upload_host_to_dev(dst, terms.data(), terms.size() * sizeof(ZcFactoredTerm), false);
            return dst;
        };
        impl_->d_factored_linear = upload_terms(off_factored_linear, factored.linear);
        impl_->d_factored_quadratic = upload_terms(off_factored_quadratic, factored.quadratic);
        impl_->d_factored_cubic = upload_terms(off_factored_cubic, factored.cubic);
    }
    if (!tau.empty()) {
        ARCHZKP_CHECK(tau.size() == ell);
        check_cuda(cudaMemcpyAsync(impl_->d_tau_local, tau.data(), tau.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_tau");
    }

    auto bind_cols = [&](std::span<const GpuZeroCheckColInput> src,
                         const std::vector<ColPlan>& plans,
                         std::vector<Impl::DevCol>& dst) {
        dst.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& dc = dst[c];
            const auto& cp = plans[c];
            dc.mask = src[c].bit_dep_mask;
            dc.init_len = cp.expected;
            dc.cur_len = cp.expected;
            dc.strip_len = cp.strip_len;
            dc.s_bits = cp.s_bits;
            dc.first_s_bit = cp.first_s_bit;
            dc.is_streamed_host = cp.is_streamed_host;
            dc.compact_fp = src[c].compact_fp;
            dc.cur_bank = 0U;
            dc.buf_a = cp.has_buf_a ? reinterpret_cast<ExtField*>(base + cp.off_buf_a) : nullptr;
            dc.buf_b = cp.has_buf_b ? reinterpret_cast<ExtField*>(base + cp.off_buf_b) : nullptr;
            dc.d_strip_fold = cp.has_strip_fold ? reinterpret_cast<ExtField*>(base + cp.off_strip_fold) : nullptr;

            if (cp.is_gpu_eq) {
                dc.is_fp = false;
                auto* dst_ext = reinterpret_cast<ExtField*>(base + cp.off_init);
                dc.init_ext_ptr = dst_ext;
                const uint32_t m = static_cast<uint32_t>(src[c].eq_target_point.size());
                if (m == 0U) {
                    const ExtField one = ExtField::one();
                    check_cuda(cudaMemcpyAsync(dst_ext, &one, sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                               "memcpy zc eq0");
                } else {
                    auto* d_pt = reinterpret_cast<ExtField*>(base + cp.off_pt);
                    check_cuda(cudaMemcpyAsync(d_pt, src[c].eq_target_point.data(),
                                               m * sizeof(ExtField), cudaMemcpyHostToDevice, ctx.stream),
                               "memcpy zc eq_pt");
                    launch_build_eq_table_gpu(d_pt, m, dst_ext, ctx);
                }
            } else if (src[c].is_fp) {
                dc.is_fp = true;
                dc.host_fp_ptr = src[c].fp_data.data();
                if (cp.is_cached) {
                    dc.init_fp_ptr = cp.cached_fp;
                } else if (cp.is_streamed_host) {
                    dc.d_strip_raw_fp[0] = reinterpret_cast<Fp*>(base + cp.off_strip_raw[0]);
                    dc.d_strip_raw_fp[1] = reinterpret_cast<Fp*>(base + cp.off_strip_raw[1]);
                } else {
                    auto* dst_fp = reinterpret_cast<Fp*>(base + cp.off_init);
                    dc.init_fp_ptr = dst_fp;
                    if (dc.compact_fp.source != nullptr) {
                        if (compact_offsets.erase(compact_key(dc.compact_fp, cp.expected)) != 0) {
                            ARCHZKP_CHECK(decode_projected_fp(dc.compact_fp, 0, cp.expected, dst_fp, ctx, ctx.stream));
                        }
                    } else {
                        ctx.upload_host_to_dev(dst_fp, src[c].fp_data.data(), cp.expected * sizeof(Fp), false);
                    }
                }
            } else {
                dc.is_fp = false;
                dc.host_ext_ptr = src[c].ext_data.data();
                if (cp.is_cached) {
                    dc.init_ext_ptr = cp.cached_ext;
                } else if (cp.is_streamed_host) {
                    dc.d_strip_raw_ext[0] = reinterpret_cast<ExtField*>(base + cp.off_strip_raw[0]);
                    dc.d_strip_raw_ext[1] = reinterpret_cast<ExtField*>(base + cp.off_strip_raw[1]);
                } else {
                    auto* dst_ext = reinterpret_cast<ExtField*>(base + cp.off_init);
                    dc.init_ext_ptr = dst_ext;
                    ctx.upload_host_to_dev(dst_ext, src[c].ext_data.data(), cp.expected * sizeof(ExtField), false);
                }
            }
        }
    };

    bind_cols(priv_cols, priv_plans, impl_->priv_cols);
    bind_cols(pub_cols, pub_plans, impl_->pub_cols);
    impl_->h_priv_meta.resize(priv_cols.size());
    impl_->h_pub_meta.resize(pub_cols.size());
}

CudaZeroCheckSession::~CudaZeroCheckSession() = default;

uint32_t CudaZeroCheckSession::stream_rounds() const noexcept {
    return impl_->stream_rounds;
}

void CudaZeroCheckSession::eval_round(uint32_t r,
                                      std::span<const ExtField> eq_lo,
                                      std::span<const ExtField> eq_hi,
                                      std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->ell - 1U - r;
    const size_t half_dom = size_t(1) << rem;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    const ExtField* d_elo = nullptr;
    const ExtField* d_ehi = nullptr;
    if (impl_->is_eq_mode) {
        ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()));
        ARCHZKP_CHECK(eq_lo.size() * eq_hi.size() == half_dom);
        lo_mask = eq_lo.size() - 1ULL;
        log2_n_lo = log2_exact_u64(eq_lo.size());
        ctx.ensure_eq_bufs(eq_lo.size(), eq_hi.size());
        check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_eq_lo");
        check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_eq_hi");
        d_elo = ctx.d_eq_lo;
        d_ehi = ctx.d_eq_hi;
    }

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, evals_out);
}

void CudaZeroCheckSession::eval_round_gpu_eq(uint32_t r, std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->ell - 1U - r;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    const ExtField* d_elo = nullptr;
    const ExtField* d_ehi = nullptr;
    if (impl_->is_eq_mode) {
        ARCHZKP_CHECK(impl_->has_tau && impl_->d_tau_local != nullptr);
        const uint32_t m_lo = rem / 2U;
        const uint32_t m_hi = rem - m_lo;
        const size_t n_lo = size_t(1) << m_lo;
        const size_t n_hi = size_t(1) << m_hi;
        lo_mask = n_lo - 1ULL;
        log2_n_lo = m_lo;
        ctx.ensure_eq_bufs(n_lo, n_hi);
        launch_build_split_eq_pair(impl_->d_tau_local + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);
        d_elo = ctx.d_eq_lo;
        d_ehi = ctx.d_eq_hi;
    }

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, evals_out);
}

void CudaZeroCheckSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();

    if (impl_->stream_rounds > 0U && r < impl_->stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->stream_rounds) {
            return;
        }
        const uint32_t S = impl_->stream_rounds;
        const uint32_t sb = impl_->strip_bits;
        const size_t num_strips = size_t(1) << (impl_->ell - sb);
        impl_->upload_all_col_fold_weights(S, ctx);

        bool any_streamed_fold = false;
        for (const auto& col : impl_->priv_cols) {
            if (col.s_bits > 0U && col.is_streamed_host) any_streamed_fold = true;
        }
        for (const auto& col : impl_->pub_cols) {
            if (col.s_bits > 0U && col.is_streamed_host) any_streamed_fold = true;
        }

        auto prefetch_fold_strip = [&](size_t hi, uint32_t slot, cudaStream_t copy_st) {
            auto do_vec = [&](std::vector<Impl::DevCol>& cols) {
                for (auto& col : cols) {
                    if (col.s_bits == 0U || !col.is_streamed_host) continue;
                    const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                    if ((static_cast<uint64_t>(hi) & ~hi_mask) != 0ULL) continue;
                    const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                    const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;
                    if (col.is_fp) {
                        col.load_fp_strip(slot, raw_off, ctx, copy_st);
                    } else {
                        ctx.upload_host_to_dev_on_stream(
                            col.d_strip_raw_ext[slot], col.host_ext_ptr + raw_off,
                            col.strip_len * sizeof(ExtField), copy_st, false);
                    }
                }
            };
            do_vec(impl_->priv_cols);
            do_vec(impl_->pub_cols);
        };

        auto launch_fold_strip = [&](size_t hi, uint32_t slot) {
            auto do_vec = [&](std::vector<Impl::DevCol>& cols, size_t col_w_base) {
                for (size_t c = 0; c < cols.size(); ++c) {
                    auto& col = cols[c];
                    if (col.s_bits == 0U) continue;
                    const uint64_t hi_mask = (sb >= 64U) ? 0ULL : (col.mask >> sb);
                    if ((static_cast<uint64_t>(hi) & ~hi_mask) != 0ULL) continue;
                    const uint64_t c_hi_idx = host_compact_bits_u64(static_cast<uint64_t>(hi), hi_mask);
                    const size_t raw_off = static_cast<size_t>(c_hi_idx) * col.strip_len;
                    const size_t out_len = col.strip_len >> col.s_bits;
                    const size_t out_off = static_cast<size_t>(c_hi_idx) * out_len;
                    ARCHZKP_CHECK(col.buf_a != nullptr && out_len >= 1ULL);

                    const Fp* raw_fp = nullptr;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        raw_fp = col.is_fp ? col.d_strip_raw_fp[slot] : nullptr;
                        raw_ext = col.is_fp ? nullptr : col.d_strip_raw_ext[slot];
                    } else {
                        raw_fp = col.is_fp ? (col.init_fp_ptr + raw_off) : nullptr;
                        raw_ext = col.is_fp ? nullptr : (col.init_ext_ptr + raw_off);
                    }

                    const unsigned blocks = static_cast<unsigned>(
                        std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                    if (col.s_bits == 1U) {
                        const ExtField g_only = impl_->saved_gammas[col.first_s_bit];
                        if (col.is_fp) {
                            lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_fp, out_len, g_only, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream lift_fold_mle_fp_kernel");
                        } else {
                            fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_ext, out_len, g_only, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_mle_ext_kernel");
                        }
                    } else {
                        const ExtField* d_w = impl_->d_col_fold_w + (col_w_base + c) * 64ULL;
                        if (col.is_fp) {
                            zc_fold_multi_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_fp, out_len, col.s_bits, d_w, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_multi_fp");
                        } else {
                            zc_fold_multi_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                raw_ext, out_len, col.s_bits, d_w, col.buf_a + out_off);
                            check_cuda(cudaGetLastError(), "zc stream fold_multi_ext");
                        }
                    }
                }
            };
            do_vec(impl_->priv_cols, 0ULL);
            do_vec(impl_->pub_cols, impl_->priv_cols.size());
        };

        if (!any_streamed_fold || num_strips <= 1ULL) {
            for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                if (any_streamed_fold) {
                    prefetch_fold_strip(hi, 0U, ctx.stream);
                }
                launch_fold_strip(hi, 0U);
            }
        } else {
            check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "zc fold rec init comp0");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "zc fold rec init comp1");
            DualStreamGuard ds_guard{ctx};

            check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U), "zc fold wait init comp0");
            prefetch_fold_strip(0ULL, 0U, ctx.copy_stream);
            check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "zc fold rec h2d0");

            for (size_t hi = 0ULL; hi < num_strips; ++hi) {
                const uint32_t cur = static_cast<uint32_t>(hi & 1ULL);
                const uint32_t nxt = cur ^ 1U;
                check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "zc fold wait h2d");
                launch_fold_strip(hi, cur);
                check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "zc fold rec comp");

                if (hi + 1ULL < num_strips) {
                    check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U), "zc fold wait comp");
                    prefetch_fold_strip(hi + 1ULL, nxt, ctx.copy_stream);
                    check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "zc fold rec h2d");
                }
            }
            ds_guard.active = false;
        }

        auto finalize_cols = [](std::vector<Impl::DevCol>& cols) {
            for (auto& col : cols) {
                if (col.s_bits > 0U) {
                    col.is_fp = false;
                    col.cur_bank = 1U;
                    col.cur_len = col.init_len >> col.s_bits;
                }
            }
        };
        finalize_cols(impl_->priv_cols);
        finalize_cols(impl_->pub_cols);
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc stream fold_round");
        return;
    }

    auto fold_vec = [&](std::vector<Impl::DevCol>& cols) {
        for (auto& col : cols) {
            if (((col.mask >> r) & 1ULL) == 0ULL) continue;
            const size_t nh = col.cur_len >> 1;
            ARCHZKP_CHECK(nh >= 1);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (col.cur_bank == 0U) {
                ARCHZKP_CHECK(col.buf_a != nullptr);
                if (col.is_fp) {
                    lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        col.init_fp_ptr, nh, gamma_r, col.buf_a);
                    check_cuda(cudaGetLastError(), "zc lift_fold_mle_fp_kernel");
                    col.is_fp = false;
                } else {
                    fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        col.init_ext_ptr, nh, gamma_r, col.buf_a);
                    check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank0");
                }
                col.cur_bank = 1U;
            } else if (col.cur_bank == 1U) {
                ARCHZKP_CHECK(col.buf_b != nullptr);
                fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    col.buf_a, nh, gamma_r, col.buf_b);
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank1");
                col.cur_bank = 2U;
            } else {
                ARCHZKP_CHECK(col.buf_a != nullptr);
                fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    col.buf_b, nh, gamma_r, col.buf_a);
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel bank2");
                col.cur_bank = 1U;
            }
            col.cur_len = nh;
        }
    };
    fold_vec(impl_->priv_cols);
    fold_vec(impl_->pub_cols);
}

void CudaZeroCheckSession::download_state(std::vector<std::vector<ExtField>>& priv_ext_out,
                                          std::vector<std::vector<ExtField>>& pub_ext_out) {
    auto& ctx = iop_ctx();
    std::vector<std::pair<size_t, std::vector<Fp>>> fp_priv_tmp;
    std::vector<std::pair<size_t, std::vector<Fp>>> fp_pub_tmp;

    priv_ext_out.resize(impl_->priv_cols.size());
    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        priv_ext_out[c].resize(col.cur_len);
        if (col.is_fp) {
            fp_priv_tmp.emplace_back(c, std::vector<Fp>(col.cur_len));
            check_cuda(cudaMemcpyAsync(fp_priv_tmp.back().second.data(), col.init_fp_ptr,
                                       col.cur_len * sizeof(Fp), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl priv fp");
        } else {
            check_cuda(cudaMemcpyAsync(priv_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl priv ext");
        }
    }

    pub_ext_out.resize(impl_->pub_cols.size());
    for (size_t c = 0; c < impl_->pub_cols.size(); ++c) {
        const auto& col = impl_->pub_cols[c];
        pub_ext_out[c].resize(col.cur_len);
        if (col.is_fp) {
            fp_pub_tmp.emplace_back(c, std::vector<Fp>(col.cur_len));
            check_cuda(cudaMemcpyAsync(fp_pub_tmp.back().second.data(), col.init_fp_ptr,
                                       col.cur_len * sizeof(Fp), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl pub fp");
        } else {
            check_cuda(cudaMemcpyAsync(pub_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl pub ext");
        }
    }

    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc download_state");

    for (const auto& [c, fp_v] : fp_priv_tmp) {
        for (size_t i = 0; i < fp_v.size(); ++i) priv_ext_out[c][i] = ExtField(fp_v[i]);
    }
    for (const auto& [c, fp_v] : fp_pub_tmp) {
        for (size_t i = 0; i < fp_v.size(); ++i) pub_ext_out[c][i] = ExtField(fp_v[i]);
    }
}

void CudaZeroCheckSession::fetch_endpoints(std::span<ExtField> priv_end_out,
                                           std::span<ExtField> pub_end_out) {
    ARCHZKP_CHECK(priv_end_out.size() == impl_->priv_cols.size());
    ARCHZKP_CHECK(pub_end_out.size() == impl_->pub_cols.size());
    auto& ctx = iop_ctx();
    std::vector<std::pair<size_t, Fp>> fp_priv_vals, fp_pub_vals;
    fp_priv_vals.reserve(impl_->priv_cols.size());
    fp_pub_vals.reserve(impl_->pub_cols.size());

    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        ARCHZKP_CHECK(col.cur_len == 1);
        if (col.is_fp) {
            fp_priv_vals.emplace_back(c, Fp::zero());
            check_cuda(cudaMemcpyAsync(&fp_priv_vals.back().second, col.init_fp_ptr, sizeof(Fp),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end fp");
        } else {
            check_cuda(cudaMemcpyAsync(&priv_end_out[c], col.cur_ext_ptr(), sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end ext");
        }
    }
    for (size_t c = 0; c < impl_->pub_cols.size(); ++c) {
        const auto& col = impl_->pub_cols[c];
        ARCHZKP_CHECK(col.cur_len == 1);
        if (col.is_fp) {
            fp_pub_vals.emplace_back(c, Fp::zero());
            check_cuda(cudaMemcpyAsync(&fp_pub_vals.back().second, col.init_fp_ptr, sizeof(Fp),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end pub fp");
        } else {
            check_cuda(cudaMemcpyAsync(&pub_end_out[c], col.cur_ext_ptr(), sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end pub ext");
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc fetch_endpoints");
    for (const auto& [c, v] : fp_priv_vals) priv_end_out[c] = ExtField(v);
    for (const auto& [c, v] : fp_pub_vals) pub_end_out[c] = ExtField(v);
}

// ============================================================================
// GPU Pass-1 Streaming LogUp-GKR Root Reduction (Reusable Arena + Cache!)
// ============================================================================

struct CudaLogUpGkrUpperLayers::Impl {
    uint32_t layer;
    DeviceBuf<uint8_t> slab;
};

CudaLogUpGkrUpperLayers::CudaLogUpGkrUpperLayers() = default;
CudaLogUpGkrUpperLayers::~CudaLogUpGkrUpperLayers() = default;

uint64_t CudaLogUpGkrUpperLayers::size_bytes() const noexcept {
    return impl_ ? impl_->slab.capacity() : 0ULL;
}

void CudaLogUpGkrUpperLayers::reset() noexcept {
    impl_.reset();
}

namespace {

void build_logup_layers(DeviceLogUpSourceBundle& bundle,
                        uint32_t depth,
                        uint32_t first_layer,
                        ExtField* slab_p,
                        ExtField* slab_q,
                        IopGpuContext& ctx) {
    const size_t len = size_t(1) << (bundle.ell - depth);
    const size_t cap = bundle.any_streamed ? std::min<size_t>(len, kLogUpSourceStripLeaves >> depth) : len;
    bundle.for_each_reduced_strip(depth, cap, ctx, [&](const PreparedLogUpStrip& prep) {
        bundle.launch_leaf_reduce_depth_strip_prepared(
            depth, prep, slab_p + len + prep.off, slab_q + len + prep.off, ctx.d_pole, ctx);
    });
    for (uint32_t k = bundle.ell - depth; k > first_layer; --k) {
        const size_t half = size_t(1) << (k - 1U);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((half + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<blocks, 256, 0, ctx.stream>>>(
            slab_p + 2 * half, slab_q + 2 * half, half, slab_p + half, slab_q + half);
        check_cuda(cudaGetLastError(), "logup build reduce layer");
    }
}

uint32_t logup_root_depth(uint32_t ell) noexcept {
    return ell >= 24U ? 5U : (ell >= 18U ? 4U : 1U);
}

size_t logup_root_strip_cap(uint64_t num_rows, uint32_t depth, bool streamed) noexcept {
    return std::min<size_t>(num_rows >> depth, streamed ? kLogUpSourceStripLeaves >> depth : 1ULL << 22);
}

struct LogUpRootSlab {
    size_t qa;
    size_t pb;
    size_t qb;
    size_t bytes;

    explicit LogUpRootSlab(size_t cap) noexcept
        : qa(align_up_256(cap * sizeof(ExtField))),
          pb(align_up_256(qa + cap * sizeof(ExtField))),
          qb(align_up_256(pb + std::max<size_t>(1, cap >> 1) * sizeof(ExtField))),
          bytes(align_up_256(qb + std::max<size_t>(1, cap >> 1) * sizeof(ExtField))) {}
};

uint64_t rounded_logup_arena(uint64_t bytes) noexcept {
    constexpr auto gran = IopGpuContext::kArenaGranularity;
    return ((bytes + gran - 1) / gran) * gran;
}

std::pair<ExtField, ExtField> reduce_logup_root(const GpuLogUpSegmentSource& src,
                                              bool& pole_hit_out,
                                              uint64_t cache_budget_bytes,
                                              DeviceBuf<uint8_t>& cached_slab,
                                              uint32_t& cached_layer) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    pole_hit_out = false;
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    const uint32_t ell = log2_exact_u64(src.num_rows);
    const uint32_t depth = logup_root_depth(ell);
    const auto source_budget = logup_source_vram(src, ctx);
    if (!ctx.arena_in_use && ctx.arena_cap != 0 && cuda_query_free_vram_bytes() < source_budget.streamed) {
        ctx.release_device_scratch();
    }
    const size_t initial_cap = static_cast<size_t>(std::min(src.num_rows, kLogUpSourceStripLeaves) >> 1U);
    DeviceLogUpSourceBundle bundle;
    DualStreamGuard sync_on_error{ctx};
    bundle.init(src, LogUpSourceMode::Streamed, initial_cap, 0ULL, ctx);
    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_root d_pole");

    const size_t top_len = static_cast<size_t>(src.num_rows >> depth);
    const uint32_t top_layer = ell - depth;
    if (bundle.any_streamed && ell >= 28U && top_layer <= 25U) {
        // A 2^30-leaf tree needs 2^25 boundary nodes to keep the streamed tail at five layers.
        const size_t slab_elems = 2ULL * top_len;
        const size_t cache_bytes = 2ULL * slab_elems * sizeof(ExtField);
        if (cache_bytes <= cache_budget_bytes &&
            cuda_query_free_vram_bytes() >= cache_bytes + (4ULL << 30)) {
            uint8_t* slab = nullptr;
            if (cudaMalloc(&slab, cache_bytes) == cudaSuccess) {
                cached_slab.adopt(slab, cache_bytes);
                cached_layer = top_layer;
                auto* p = reinterpret_cast<ExtField*>(slab);
                auto* q = p + slab_elems;
                build_logup_layers(bundle, depth, 0U, p, q, ctx);
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, p + 1, sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream), "copy lu_root cached p");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out + 1, q + 1, sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream), "copy lu_root cached q");
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    auto finish = [&] {
        check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream), "copy lu_root pole");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_root finish");
        sync_on_error.active = false;
        pole_hit_out = (*ctx.h_pole_out != 0U);
        return std::pair{ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
    };
    if (cached_slab.get() == nullptr) {
        const size_t cap = logup_root_strip_cap(src.num_rows, depth, bundle.any_streamed);
        const LogUpRootSlab layout(cap);
        DeviceBuf<uint8_t> owned;
        struct ArenaGuard {
            bool borrowed = false;
            ~ArenaGuard() { iop_ctx().release_arena(borrowed); }
        } arena;
        auto* slab = ctx.acquire_arena(layout.bytes, owned, arena.borrowed);
        auto* pa = reinterpret_cast<ExtField*>(slab);
        auto* qa = reinterpret_cast<ExtField*>(slab + layout.qa);
        auto* pb = reinterpret_cast<ExtField*>(slab + layout.pb);
        auto* qb = reinterpret_cast<ExtField*>(slab + layout.qb);
        DualStreamGuard sync_arena_on_error{ctx};

        const std::array<ExtField, 2> init_acc{ExtField::zero(), ExtField::one()};
        ctx.upload_host_to_dev(ctx.d_acc3, init_acc.data(), sizeof(init_acc), false);
        bundle.for_each_reduced_strip(depth, cap, ctx, [&](const PreparedLogUpStrip& prep) {
            bundle.launch_leaf_reduce_depth_strip_prepared(depth, prep, pa, qa, ctx.d_pole, ctx);
            auto* cur_p = pa;
            auto* cur_q = qa;
            auto* nxt_p = pb;
            auto* nxt_q = qb;
            for (size_t half = prep.take >> 1; half != 0; half >>= 1) {
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((half + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_reduce_layer_kernel<<<blocks, 256, 0, ctx.stream>>>(cur_p, cur_q, half, nxt_p, nxt_q);
                check_cuda(cudaGetLastError(), "lu_root reduce layer");
                std::swap(cur_p, nxt_p);
                std::swap(cur_q, nxt_q);
            }
            logup_gkr_accum_root_pair_kernel<<<1, 1, 0, ctx.stream>>>(cur_p, cur_q, ctx.d_acc3);
            check_cuda(cudaGetLastError(), "lu_root accumulate strip");
        });
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, sizeof(init_acc),
                                   cudaMemcpyDeviceToHost, ctx.stream), "copy lu_root acc2");
        const auto root = finish();
        sync_arena_on_error.active = false;
        return root;
    }
    return finish();
}

}  // namespace

uint64_t cuda_logup_gkr_estimate_root_vram_bytes(const GpuLogUpSegmentSource& src) noexcept {
    const auto source = logup_source_vram(src, iop_ctx());
    if (!source.valid) return UINT64_MAX;
    const uint32_t depth = logup_root_depth(log2_exact_u64(src.num_rows));
    const LogUpRootSlab slab(logup_root_strip_cap(src.num_rows, depth, source.uses_strips));
    return source.streamed + rounded_logup_arena(slab.bytes);
}

std::pair<ExtField, ExtField> cuda_logup_gkr_reduce_root_from_source(const GpuLogUpSegmentSource& src,
                                                                     bool& pole_hit_out) {
    DeviceBuf<uint8_t> cached_slab;
    uint32_t cached_layer = 0U;
    return reduce_logup_root(src, pole_hit_out, 0ULL, cached_slab, cached_layer);
}

std::pair<ExtField, ExtField> cuda_logup_gkr_reduce_root_from_source(
    const GpuLogUpSegmentSource& src, bool& pole_hit_out,
    CudaLogUpGkrUpperLayers& upper_layers, uint64_t cache_budget_bytes) {
    upper_layers.reset();
    DeviceBuf<uint8_t> cached_slab;
    uint32_t cached_layer = 0U;
    const auto root = reduce_logup_root(src, pole_hit_out, cache_budget_bytes, cached_slab, cached_layer);
    if (cached_slab.get() != nullptr && !pole_hit_out) {
        upper_layers.impl_ = std::make_unique<CudaLogUpGkrUpperLayers::Impl>(
            CudaLogUpGkrUpperLayers::Impl{cached_layer, std::move(cached_slab)});
    }
    return root;
}

// ============================================================================
// Persistent-HBM3 GPU LogUp-GKR Tree Engine (Dynamic rebuilt in [0..5]!)
// ============================================================================

struct CudaLogUpGkrTree::Impl {
    static constexpr size_t kStripCapS1 = 1ULL << 22;   // 4M elems/half when S == 1 (<= 384 MiB)
    static constexpr size_t kStripCapSGe2 = 1ULL << 21; // 2M elems/half when S >= 2 (<= 192 MiB, no d_strip_f!)
    static constexpr uint32_t kMaxLayerStreamRounds = 6U;

    uint32_t ell = 0U;
    uint32_t rebuilt = 0U;
    uint32_t slab_max_layer = 0U;
    uint64_t num_rows = 0ULL;
    size_t arena_bytes = 0ULL;

    DeviceLogUpSourceBundle src_bundle;

    bool borrowed_arena = false;
    DeviceBuf<uint8_t> owned_arena;
    uint8_t* arena_base = nullptr;
    DeviceBuf<uint8_t> upper_slab;
    std::unique_ptr<GpuLogUpSegmentSource> deferred_source;
    LogUpSourceMode source_mode = LogUpSourceMode::Streamed;

    // Phase A slab pointers (1-indexed binary-tree slab storing layers 0 .. slab_max_layer)
    ExtField* d_slab_p = nullptr;
    ExtField* d_slab_q = nullptr;

    // Active layer state
    uint32_t active_k = 0U;
    uint32_t active_leaf_depth = 0U;      // ell - 1 - k (0 for bottom layer, >= 1 for rebuilt layers)
    uint32_t active_stream_rounds = 1U;   // S in [1..6] for Phase B; 1 for Phase A
    size_t active_strip_elems = 0ULL;
    bool active_is_phase_b = false;
    bool active_is_unit_p = false;
    bool active_is_unit_fp = false;
    bool bottom_cached_in_strip = false;
    bool cur_in_slab_or_strip = false;
    bool has_tau = false;
    size_t cur_len = 0ULL;
    std::array<ExtField, kMaxLayerStreamRounds> saved_gammas{};

    // Phase A round-0 read pointers into d_slab
    const ExtField* slab_p0 = nullptr;
    const ExtField* slab_q0 = nullptr;
    const ExtField* slab_p1 = nullptr;
    const ExtField* slab_q1 = nullptr;

    // Active resident buffers (carved inside arena_base)
    ExtField* d_cur_p0 = nullptr;
    ExtField* d_cur_q0 = nullptr;
    ExtField* d_cur_p1 = nullptr;
    ExtField* d_cur_q1 = nullptr;
    ExtField* d_nxt_p0 = nullptr;
    ExtField* d_nxt_q0 = nullptr;
    ExtField* d_nxt_p1 = nullptr;
    ExtField* d_nxt_q1 = nullptr;

    // Phase B strip scratch buffers (carved inside arena_base; d_strip_f_* eliminated via fused fold+eval!)
    ExtField* d_strip_p0 = nullptr;
    ExtField* d_strip_q0 = nullptr;
    ExtField* d_strip_p1 = nullptr;
    ExtField* d_strip_q1 = nullptr;

    ~Impl() {
        auto& ctx = iop_ctx();
        if (!src_bundle.compact_device_owners.empty()) {
            const DualStreamGuard sync{ctx};
        }
        ctx.release_arena(borrowed_arena);
    }

    static uint32_t clamp_rebuilt(uint32_t ell_in, uint32_t req_rebuilt) noexcept {
        if (ell_in <= 1U) return 0U;
        const uint32_t max_r = std::min(kMaxRebuilt, ell_in - 2U);
        return std::min(req_rebuilt, max_r);
    }

    static size_t phase_b_strip_cap(uint32_t k, uint32_t leaf_depth, uint32_t S, bool any_streamed) noexcept {
        const size_t half_k = size_t(1) << k;
        size_t cap = std::min<size_t>(half_k, (S == 1U) ? kStripCapS1 : kStripCapSGe2);
        if (any_streamed) {
            const uint32_t num_stripes = 1U << (leaf_depth + 1U);
            const size_t stream_lim = std::max<size_t>(size_t(1) << S, kLogUpSourceStripLeaves / num_stripes);
            cap = std::min(cap, stream_lim);
        }
        return cap;
    }

    static uint64_t phase_b_layer_bytes(uint32_t ell_in,
                                        uint32_t k,
                                        bool tree_is_unit_p,
                                        uint32_t S,
                                        bool any_streamed) noexcept {
        const uint32_t leaf_depth = ell_in - 1U - k;
        const bool layer_unit_p = (leaf_depth == 0U) && tree_is_unit_p;
        const size_t half_k = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half_k >> S);
        const size_t cap_nxt = std::max<size_t>(1, half_k >> (S + 1U));
        const size_t strip_cap = phase_b_strip_cap(k, leaf_depth, S, any_streamed);
        const size_t num_arr = layer_unit_p ? 2ULL : 4ULL;

        size_t off = 0;
        auto sim_carve = [&](size_t cnt) {
            off = align_up_256(off) + cnt * sizeof(ExtField);
        };
        for (size_t i = 0; i < num_arr; ++i) sim_carve(cap_cur);
        for (size_t i = 0; i < num_arr; ++i) sim_carve(cap_nxt);
        for (size_t i = 0; i < num_arr; ++i) sim_carve(strip_cap);
        return align_up_256(off);
    }

    static uint32_t choose_phase_b_S(uint32_t ell_in,
                                     uint32_t k,
                                     bool tree_is_unit_p,
                                     uint64_t budget_bytes,
                                     bool any_streamed) noexcept {
        const uint32_t max_s = std::min(k, kMaxLayerStreamRounds);
        for (uint32_t s = 1U; s <= max_s; ++s) {
            if (phase_b_layer_bytes(ell_in, k, tree_is_unit_p, s, any_streamed) <= budget_bytes) {
                return s;
            }
        }
        return std::max(1U, max_s);
    }

    static uint64_t compute_arena_bytes(uint32_t ell_in, bool tree_is_unit_p, uint32_t req_rebuilt) noexcept {
        const uint32_t rb = clamp_rebuilt(ell_in, req_rebuilt);
        const uint32_t top_layer = ell_in - 1U - rb;
        const uint64_t slab_n = 1ULL << (top_layer + 1U);
        const uint64_t slab_bytes = align_up_256(align_up_256(slab_n * sizeof(ExtField)) + slab_n * sizeof(ExtField));
        uint64_t need = slab_bytes;
        for (uint32_t k = top_layer; k < ell_in; ++k) {
            const uint32_t s = choose_phase_b_S(ell_in, k, tree_is_unit_p, slab_bytes, /*any_streamed=*/false);
            const uint64_t lb = phase_b_layer_bytes(ell_in, k, tree_is_unit_p, s, /*any_streamed=*/false);
            if (lb > need) need = lb;
        }
        return align_up_256(need + 4096ULL);
    }

    LogUpSourceMode admit_source(const GpuLogUpSegmentSource& src, uint64_t reserve_bytes,
                                 size_t upper_reclaim, const IopGpuContext& ctx) const {
        const auto source = logup_source_vram(src, ctx);
        const uint64_t tree_bytes = rounded_logup_arena(arena_bytes) + reserve_bytes;
        const uint64_t free = cuda_query_free_vram_bytes_with_reclaim(ctx.idle_device_scratch_bytes() + upper_reclaim);
        ARCHZKP_CHECK(source.valid && free >= tree_bytes + source.required());
        return free >= tree_bytes + source.resident ? LogUpSourceMode::Resident : LogUpSourceMode::Streamed;
    }

    void init_source(const GpuLogUpSegmentSource& src, LogUpSourceMode mode,
                     uint64_t reserve_bytes, IopGpuContext& ctx) {
        const uint64_t source_and_reserve = reserve_bytes + logup_source_vram(src, ctx).bytes_for(mode);
        const uint64_t arena_alloc = rounded_logup_arena(arena_bytes);
        const bool reuses_arena = !ctx.arena_in_use && ctx.arena_cap >= arena_bytes;
        const uint64_t total = arena_alloc + source_and_reserve;
        if (cuda_iop_effective_free_vram_bytes() < total ||
            (reuses_arena && cuda_query_free_vram_bytes() < source_and_reserve)) {
            // Upper-layer proving can grow the equality buffers, and an idle
            // arena can be larger than the lower layers' admitted allocation.
            ctx.release_device_scratch();
        }
        arena_base = ctx.acquire_arena(arena_bytes, owned_arena, borrowed_arena);
        const size_t cap = static_cast<size_t>(std::min(num_rows, kLogUpSourceStripLeaves) >> 1U);
        src_bundle.init(src, mode, cap, reserve_bytes, ctx);
    }

    void build_slab(uint32_t first_layer, std::string_view stmt_id, IopGpuContext& ctx) {
        setup_phase_a_slab_ptrs();
        check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset gkr_tree d_pole");
        build_logup_layers(src_bundle, ell - slab_max_layer, first_layer, d_slab_p, d_slab_q, ctx);
        check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream), "copy gkr_tree pole");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree build");
        if (*ctx.h_pole_out != 0U) {
            throw LogUpPoleAbortError("LogUp-GKR denominator pole detected on GPU in " + std::string(stmt_id));
        }
    }

    void setup_phase_a_slab_ptrs() noexcept {
        const size_t slab_n = size_t(1) << (slab_max_layer + 1U);
        size_t off = 0;
        auto carve = [&](size_t count) -> ExtField* {
            const size_t cur = align_up_256(off);
            off = cur + count * sizeof(ExtField);
            return reinterpret_cast<ExtField*>(arena_base + cur);
        };
        d_slab_p = carve(slab_n);
        d_slab_q = carve(slab_n);
        d_cur_p0 = d_cur_q0 = d_cur_p1 = d_cur_q1 = nullptr;
        d_nxt_p0 = d_nxt_q0 = d_nxt_p1 = d_nxt_q1 = nullptr;
        d_strip_p0 = d_strip_q0 = d_strip_p1 = d_strip_q1 = nullptr;
    }

    // At Phase-A layer k (1 <= k < slab_max_layer), live children live in [2*half .. slab_n),
    // while [0 .. 2*half) holds already-proved layers [0 .. k]. Aliasing d_cur into d_slab_p[0..2*half)
    // and d_nxt into d_slab_q[0..2*half) is 100% disjoint -> 0 extra Phase-A VRAM!
    void setup_phase_a_layer_ptrs(uint32_t k) noexcept {
        setup_phase_a_slab_ptrs();
        const size_t half = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half >> 1);
        const size_t cap_nxt = std::max<size_t>(1, half >> 2);
        d_cur_p0 = d_slab_p;
        d_cur_q0 = d_slab_p + cap_cur;
        d_cur_p1 = d_slab_p + 2 * cap_cur;
        d_cur_q1 = d_slab_p + 3 * cap_cur;
        d_nxt_p0 = d_slab_q;
        d_nxt_q0 = d_slab_q + cap_nxt;
        d_nxt_p1 = d_slab_q + 2 * cap_nxt;
        d_nxt_q1 = d_slab_q + 3 * cap_nxt;
    }

    void setup_phase_b_layer_ptrs(uint32_t k) {
        const uint32_t leaf_depth = ell - 1U - k;
        const uint32_t S = choose_phase_b_S(ell, k, src_bundle.is_unit_p, arena_bytes, src_bundle.any_streamed);
        const size_t half_k = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half_k >> S);
        const size_t cap_nxt = std::max<size_t>(1, half_k >> (S + 1U));
        const size_t strip_cap = phase_b_strip_cap(k, leaf_depth, S, src_bundle.any_streamed);

        active_leaf_depth = leaf_depth;
        active_stream_rounds = S;
        active_strip_elems = strip_cap;
        d_slab_p = d_slab_q = nullptr;
        slab_p0 = slab_q0 = slab_p1 = slab_q1 = nullptr;

        size_t off = 0;
        auto carve = [&](size_t count) -> ExtField* {
            const size_t cur = align_up_256(off);
            off = cur + count * sizeof(ExtField);
            return reinterpret_cast<ExtField*>(arena_base + cur);
        };

        if (active_is_unit_p) {
            d_cur_p0 = d_cur_p1 = d_nxt_p0 = d_nxt_p1 = nullptr;
            d_strip_p0 = d_strip_p1 = nullptr;
            d_cur_q0 = carve(cap_cur);
            d_cur_q1 = carve(cap_cur);
            d_nxt_q0 = carve(cap_nxt);
            d_nxt_q1 = carve(cap_nxt);
            if (!active_is_unit_fp || S >= 2U) {
                d_strip_q0 = carve(strip_cap);
                d_strip_q1 = carve(strip_cap);
            } else {
                d_strip_q0 = d_strip_q1 = nullptr;
            }
        } else {
            d_cur_p0 = carve(cap_cur);
            d_cur_q0 = carve(cap_cur);
            d_cur_p1 = carve(cap_cur);
            d_cur_q1 = carve(cap_cur);
            d_nxt_p0 = carve(cap_nxt);
            d_nxt_q0 = carve(cap_nxt);
            d_nxt_p1 = carve(cap_nxt);
            d_nxt_q1 = carve(cap_nxt);
            d_strip_p0 = carve(strip_cap);
            d_strip_q0 = carve(strip_cap);
            d_strip_p1 = carve(strip_cap);
            d_strip_q1 = carve(strip_cap);
        }
        ARCHZKP_CHECK(off <= arena_bytes);
    }

    void materialize_phase_b_strip_prepared(const PreparedLogUpStrip& prep, IopGpuContext& ctx) {
        if (active_leaf_depth == 0U) {
            if (active_is_unit_p) {
                src_bundle.launch_leaf_strip_q_only_materialize_prepared(prep, d_strip_q0, d_strip_q1, ctx);
            } else {
                src_bundle.launch_leaf_strip_materialize_prepared(
                    prep, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
            }
        } else {
            src_bundle.launch_layer_strip_materialize_prepared(
                active_k, active_leaf_depth, prep, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
        }
    }

    void materialize_phase_b_strip(uint64_t elem_off, size_t elem_take, IopGpuContext& ctx) {
        if (active_leaf_depth == 0U) {
            if (active_is_unit_p) {
                src_bundle.launch_leaf_strip_q_only_materialize(elem_off, elem_take, d_strip_q0, d_strip_q1, ctx);
            } else {
                src_bundle.launch_leaf_strip_materialize(
                    elem_off, elem_take, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
            }
        } else {
            src_bundle.launch_layer_strip_materialize(
                active_k, active_leaf_depth, elem_off, elem_take, d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, ctx);
        }
    }

    void eval_ptrs_accum(const ExtField* p0_ptr,
                         const ExtField* q0_ptr,
                         const ExtField* p1_ptr,
                         const ExtField* q1_ptr,
                         const ExtField* d_elo,
                         const ExtField* d_ehi,
                         size_t lo_mask,
                         uint32_t log2_n_lo,
                         size_t half,
                         ExtField lambda_k) {
        auto& ctx = iop_ctx();
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
        if (active_is_unit_p) {
            logup_gkr_round_evals_unit_p_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                q0_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, ctx.d_bout);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_kernel");
        }
        jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc3);
        check_cuda(cudaGetLastError(), "gkr_tree eval_ptrs accum3");
    }

    void eval_ptrs(const ExtField* p0_ptr,
                   const ExtField* q0_ptr,
                   const ExtField* p1_ptr,
                   const ExtField* q1_ptr,
                   const ExtField* d_elo,
                   const ExtField* d_ehi,
                   size_t lo_mask,
                   uint32_t log2_n_lo,
                   size_t half,
                   ExtField lambda_k,
                   std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));

        ExtField* out = num_blocks == 1U ? ctx.d_out4 : ctx.d_bout;
        if (active_is_unit_p) {
            logup_gkr_round_evals_unit_p_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                q0_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, out);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, out);
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_kernel");
        }

        if (num_blocks > 1U) {
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
            check_cuda(cudaGetLastError(), "gkr_tree reduce3");
        }
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr_tree out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree eval");
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }

    // Unified evaluator shared by BOTH eval_layer_round and eval_layer_round_gpu_eq!
    void eval_layer_round_impl(uint32_t r,
                               const ExtField* d_elo,
                               const ExtField* d_ehi,
                               size_t n_lo,
                               size_t n_hi,
                               ExtField lambda_k,
                               std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const uint32_t log2_n_lo = log2_exact_u64(n_lo);
        const size_t lo_mask = n_lo - 1ULL;
        const size_t half = n_lo * n_hi;

        // Fast path 1: Fused bottom-layer Round 0 directly from Fp (ZERO strip allocs/writes!)
        if (r == 0U && active_is_phase_b && active_leaf_depth == 0U && active_is_unit_fp) {
            const ExtField c0 = src_bundle.two_gamma + lambda_k * src_bundle.gamma2;
            ExtField c1 = lambda_k * src_bundle.gamma;
            c1.c0 += Fp::one();
            const ExtField c2 = lambda_k;
            const uint64_t half_elems = num_rows >> 1;

            if (!src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, cur_len, ctx);
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, half, d_elo, d_ehi, lo_mask, log2_n_lo, c0, c1, c2, ctx.d_bout);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_eval_unit_fp_kernel");
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr unit_fp eval");
                evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
                return;
            }

            const size_t strip_pairs_cap = active_strip_elems >> 1;
            ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
            const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
            const size_t num_strips = (n_hi + hi_cap - 1ULL) / hi_cap;
            const size_t max_elem_take = 2ULL * std::min(hi_cap, n_hi) * n_lo;
            src_bundle.ensure_multi_strip_cap(2U, max_elem_take);

            check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset gkr unit_fp acc3");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "gkr fp_r0 rec init comp0");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "gkr fp_r0 rec init comp1");
            DualStreamGuard ds_guard{ctx};

            std::array<PreparedLogUpStrip, 2> prep{};
            {
                const size_t hi_take0 = std::min(hi_cap, n_hi);
                const size_t elem_take0 = 2ULL * hi_take0 * n_lo;
                check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U), "gkr fp_r0 wait init comp0");
                prep[0] = src_bundle.prefetch_multi_strip(half_elems, 2U, 0ULL, elem_take0, 0U, ctx.copy_stream, ctx);
                check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "gkr fp_r0 rec h2d0");
            }

            for (size_t s = 0ULL; s < num_strips; ++s) {
                const uint32_t cur = static_cast<uint32_t>(s & 1ULL);
                const uint32_t nxt = cur ^ 1U;
                const size_t hi_off = s * hi_cap;
                const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
                const size_t strip_pairs = hi_take * n_lo;
                const uint64_t elem_off = 2ULL * hi_off * n_lo;
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));

                check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr fp_r0 wait h2d");
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                    prep[cur].val_devs[0], half_elems, elem_off, strip_pairs, d_elo, d_ehi + hi_off,
                    lo_mask, log2_n_lo, c0, c1, c2, ctx.d_bout);
                check_cuda(cudaGetLastError(), "gkr stream bottom_r0_eval_unit_fp");
                check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr fp_r0 rec comp");
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "gkr stream unit_fp accum3");

                if (s + 1ULL < num_strips) {
                    const size_t n_hi_off = (s + 1ULL) * hi_cap;
                    const size_t n_hi_take = std::min(hi_cap, n_hi - n_hi_off);
                    const size_t n_elem_take = 2ULL * n_hi_take * n_lo;
                    const uint64_t n_elem_off = 2ULL * n_hi_off * n_lo;
                    check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U), "gkr fp_r0 wait comp");
                    prep[nxt] = src_bundle.prefetch_multi_strip(
                        half_elems, 2U, n_elem_off, n_elem_take, nxt, ctx.copy_stream, ctx);
                    check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "gkr fp_r0 rec h2d");
                }
            }
            ds_guard.active = false;

            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr stream unit_fp acc3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr stream unit_fp");
            evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            return;
        }

        // Fast path 1b: Fused bottom-layer multi-round (r >= 1) and depth-1 (r >= 0) evaluators directly from
        // resident/compact Fp (ZERO d_strip HBM3 writes/reads, single launch per round, ExtField*Fp in inner loop!).
        if (active_is_phase_b && r < active_stream_rounds && !bottom_cached_in_strip && !src_bundle.any_streamed) {
            if (active_leaf_depth == 0U && active_is_unit_fp && r >= 1U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                const uint64_t half_elems = num_rows >> 1;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, cur_len, ctx);
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
                logup_gkr_bottom_fold_eval_multi_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, half, r, ctx.d_fold_w, d_elo, d_ehi, lo_mask, log2_n_lo,
                    src_bundle.gamma, lambda_k, ctx.d_bout);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_fold_eval_multi_unit_fp_kernel");
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr bottom_multi_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr bottom_multi_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr bottom_multi_unit_fp eval");
                evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
                return;
            }
            if (active_leaf_depth == 1U && src_bundle.is_unit_fp_fast) {
                const uint64_t half_k = 1ULL << active_k;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, cur_len, ctx);
                const unsigned num_blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
                if (r == 0U) {
                    logup_gkr_d1_eval_r0_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                        dev0, half_k, half, d_elo, d_ehi, lo_mask, log2_n_lo,
                        src_bundle.gamma_pows, lambda_k, ctx.d_bout);
                    check_cuda(cudaGetLastError(), "logup_gkr_d1_eval_r0_unit_fp_kernel");
                } else {
                    ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                    logup_gkr_d1_fold_eval_multi_unit_fp_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                        dev0, half_k, half, r, ctx.d_fold_w, d_elo, d_ehi, lo_mask, log2_n_lo,
                        src_bundle.gamma_pows, lambda_k, ctx.d_bout);
                    check_cuda(cudaGetLastError(), "logup_gkr_d1_fold_eval_multi_unit_fp_kernel");
                }
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr d1_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr d1_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr d1_unit_fp eval");
                evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
                return;
            }
        }

        // Fast path 2: Streamed Phase-B rounds r in [0 .. active_stream_rounds - 1]
        // Single GPU accumulation into ctx.d_acc3 (1 sync/round) + fused fold+eval for r >= 1 (0 d_strip_f writes)!
        if (active_is_phase_b && r < active_stream_rounds && !bottom_cached_in_strip) {
            const size_t strip_pairs_cap = active_strip_elems >> (r + 1U);
            ARCHZKP_CHECK(strip_pairs_cap >= 1ULL && n_lo <= strip_pairs_cap);
            const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
            const size_t num_strips = (n_hi + hi_cap - 1ULL) / hi_cap;
            if (r >= 1U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
            }
            check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset gkr phase_b acc3");

            auto launch_strip_eval_accum = [&](size_t hi_off, size_t strip_pairs) {
                if (r == 0U) {
                    eval_ptrs_accum(d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1,
                                    d_elo, d_ehi + hi_off, lo_mask, log2_n_lo, strip_pairs, lambda_k);
                } else {
                    const unsigned num_blocks = static_cast<unsigned>(
                        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (strip_pairs + 255ULL) / 256ULL));
                    if (active_is_unit_p) {
                        logup_gkr_fold_eval_multi2_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                            d_strip_q0, d_strip_q1, d_elo, d_ehi + hi_off, lo_mask, log2_n_lo,
                            strip_pairs, r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        check_cuda(cudaGetLastError(), "gkr_tree fold_eval_multi2");
                    } else {
                        logup_gkr_fold_eval_multi4_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
                            d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, d_elo, d_ehi + hi_off, lo_mask, log2_n_lo,
                            strip_pairs, r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        check_cuda(cudaGetLastError(), "gkr_tree fold_eval_multi4");
                    }
                    jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_acc3);
                    check_cuda(cudaGetLastError(), "gkr_tree fold_eval accum3");
                }
            };

            if (!src_bundle.any_streamed || num_strips <= 1ULL) {
                for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
                    const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
                    const size_t strip_pairs = hi_take * n_lo;
                    const size_t strip_cur = 2ULL * strip_pairs;
                    const size_t elem_take = strip_cur << r;
                    const uint64_t elem_off = (2ULL * hi_off * n_lo) << r;

                    materialize_phase_b_strip(elem_off, elem_take, ctx);
                    launch_strip_eval_accum(hi_off, strip_pairs);
                }
            } else {
                const uint64_t mat_stride = 1ULL << active_k;
                const uint32_t mat_stripes = 1U << (active_leaf_depth + 1U);
                const size_t max_elem_take = (2ULL * std::min(hi_cap, n_hi) * n_lo) << r;
                src_bundle.ensure_multi_strip_cap(mat_stripes, max_elem_take);

                check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "gkr pb rec init comp0");
                check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "gkr pb rec init comp1");
                DualStreamGuard ds_guard{ctx};

                std::array<PreparedLogUpStrip, 2> prep{};
                {
                    const size_t hi_take0 = std::min(hi_cap, n_hi);
                    const size_t elem_take0 = (2ULL * hi_take0 * n_lo) << r;
                    check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U), "gkr pb wait init comp0");
                    prep[0] = src_bundle.prefetch_multi_strip(
                        mat_stride, mat_stripes, 0ULL, elem_take0, 0U, ctx.copy_stream, ctx);
                    check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "gkr pb rec h2d0");
                }

                for (size_t s = 0ULL; s < num_strips; ++s) {
                    const uint32_t cur = static_cast<uint32_t>(s & 1ULL);
                    const uint32_t nxt = cur ^ 1U;
                    const size_t hi_off = s * hi_cap;
                    const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
                    const size_t strip_pairs = hi_take * n_lo;

                    check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr pb wait h2d");
                    materialize_phase_b_strip_prepared(prep[cur], ctx);
                    check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr pb rec comp");
                    launch_strip_eval_accum(hi_off, strip_pairs);

                    if (s + 1ULL < num_strips) {
                        const size_t n_hi_off = (s + 1ULL) * hi_cap;
                        const size_t n_hi_take = std::min(hi_cap, n_hi - n_hi_off);
                        const size_t n_elem_take = (2ULL * n_hi_take * n_lo) << r;
                        const uint64_t n_elem_off = (2ULL * n_hi_off * n_lo) << r;
                        check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U), "gkr pb wait comp");
                        prep[nxt] = src_bundle.prefetch_multi_strip(
                            mat_stride, mat_stripes, n_elem_off, n_elem_take, nxt, ctx.copy_stream, ctx);
                        check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "gkr pb rec h2d");
                    }
                }
                ds_guard.active = false;
            }

            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy gkr phase_b acc3");
            check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr phase_b eval");
            evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            return;
        }

        // Resident Phase-A (r == 0 in slab, r >= 1 in d_cur) or cached-strip Phase-B (r == 0 in d_strip, r >= S in d_cur)
        const bool use_r0_src = (r == 0U);
        const ExtField* p0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p0 : slab_p0) : d_cur_p0;
        const ExtField* q0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q0 : slab_q0) : d_cur_q0;
        const ExtField* p1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p1 : slab_p1) : d_cur_p1;
        const ExtField* q1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q1 : slab_q1) : d_cur_q1;
        eval_ptrs(p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, lo_mask, log2_n_lo, half, lambda_k, evals_out);
    }
};

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(uint32_t ell, bool is_unit_p, uint32_t rebuilt) noexcept {
    if (ell == 0U || ell > 40U) return ~0ULL;
    const uint64_t arena = Impl::compute_arena_bytes(ell, is_unit_p, rebuilt);
    return arena + kLogUpTreeHeadroom;
}

uint32_t CudaLogUpGkrTree::select_rebuilt(uint32_t ell, bool is_unit_p, uint64_t avail_vram_bytes) noexcept {
    if (ell == 0U || ell > 40U) return UINT32_MAX;
    const uint32_t max_r = (ell >= 2U) ? std::min(kMaxRebuilt, ell - 2U) : 0U;
    for (uint32_t rb = 0U; rb <= max_r; ++rb) {
        if (estimate_vram_bytes(ell, is_unit_p, rb) <= avail_vram_bytes) {
            return rb;
        }
    }
    return UINT32_MAX;
}

uint64_t cuda_logup_gkr_estimate_compacted_vram_bytes(const GpuLogUpSegmentSource& src, uint32_t rebuilt,
                                                      std::span<const Fp> compacted) noexcept {
    const auto source = logup_source_vram(src, iop_ctx(), compacted);
    if (!source.valid) return UINT64_MAX;
    const uint64_t arena_and_headroom = CudaLogUpGkrTree::estimate_vram_bytes(
        log2_exact_u64(src.num_rows), src.p_is_const_one && !src.negate_p, rebuilt);
    const uint64_t arena = arena_and_headroom - kLogUpTreeHeadroom;
    return rounded_logup_arena(arena) + source.required() + kLogUpTreeHeadroom;
}

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(const GpuLogUpSegmentSource& src, uint32_t rebuilt) noexcept {
    return cuda_logup_gkr_estimate_compacted_vram_bytes(src, rebuilt, {});
}

uint32_t CudaLogUpGkrTree::select_rebuilt(const GpuLogUpSegmentSource& src, uint64_t avail_vram_bytes) noexcept {
    const auto source = logup_source_vram(src, iop_ctx());
    if (!source.valid || source.required() > avail_vram_bytes) return UINT32_MAX;
    constexpr auto gran = IopGpuContext::kArenaGranularity;
    if (avail_vram_bytes - source.required() < kLogUpTreeHeadroom) return UINT32_MAX;
    const uint64_t arena_budget = ((avail_vram_bytes - source.required() - kLogUpTreeHeadroom) / gran) * gran;
    return select_rebuilt(log2_exact_u64(src.num_rows), src.p_is_const_one && !src.negate_p,
                          arena_budget + kLogUpTreeHeadroom);
}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                                   std::string_view stmt_id,
                                   uint32_t rebuilt)
    : CudaLogUpGkrTree(src, stmt_id, rebuilt, nullptr) {}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                                   std::string_view stmt_id,
                                   uint32_t rebuilt,
                                   CudaLogUpGkrUpperLayers& upper_layers)
    : CudaLogUpGkrTree(src, stmt_id, rebuilt, &upper_layers) {}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                                   std::string_view stmt_id,
                                   uint32_t rebuilt,
                                   CudaLogUpGkrUpperLayers* upper_layers)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    impl_->num_rows = src.num_rows;
    impl_->ell = log2_exact_u64(src.num_rows);
    impl_->rebuilt = Impl::clamp_rebuilt(impl_->ell, rebuilt);
    impl_->slab_max_layer = impl_->ell - 1U - impl_->rebuilt;
    impl_->arena_bytes = static_cast<size_t>(
        Impl::compute_arena_bytes(impl_->ell, src.p_is_const_one && !src.negate_p, impl_->rebuilt));
    impl_->source_mode = impl_->admit_source(src, kLogUpTreeHeadroom,
                                            upper_layers ? upper_layers->size_bytes() : 0, ctx);

    if (upper_layers != nullptr && upper_layers->impl_) {
        impl_->slab_max_layer = upper_layers->impl_->layer;
        ARCHZKP_CHECK(impl_->ell == impl_->slab_max_layer + 5U);
        impl_->deferred_source = std::make_unique<GpuLogUpSegmentSource>(src);
        impl_->upper_slab = std::move(upper_layers->impl_->slab);
        upper_layers->reset();
        impl_->arena_base = impl_->upper_slab.get();
        impl_->setup_phase_a_slab_ptrs();
        return;
    }

    DualStreamGuard sync_on_error{ctx};
    impl_->init_source(src, impl_->source_mode, kLogUpTreeHeadroom, ctx);
    impl_->build_slab(0U, stmt_id, ctx);
    sync_on_error.active = false;
}

CudaLogUpGkrTree::~CudaLogUpGkrTree() = default;

uint32_t CudaLogUpGkrTree::ell() const noexcept {
    return impl_->ell;
}

uint32_t CudaLogUpGkrTree::rebuilt() const noexcept {
    return impl_->rebuilt;
}

uint32_t CudaLogUpGkrTree::slab_max_layer() const noexcept {
    return impl_->slab_max_layer;
}

uint32_t CudaLogUpGkrTree::active_stream_rounds() const noexcept {
    return impl_->active_stream_rounds;
}

std::pair<ExtField, ExtField> CudaLogUpGkrTree::root_values() const {
    ARCHZKP_CHECK(impl_->d_slab_p != nullptr && impl_->d_slab_q != nullptr);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_slab_p + 1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree root p");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_slab_q + 1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree root q");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree root_values");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

void CudaLogUpGkrTree::copy_layer_to_host(uint32_t layer_idx,
                                          std::vector<ExtField>& p_out,
                                          std::vector<ExtField>& q_out) const {
    ARCHZKP_CHECK(layer_idx <= impl_->slab_max_layer);
    ARCHZKP_CHECK(impl_->d_slab_p != nullptr);
    auto& ctx = iop_ctx();
    const size_t len = size_t(1) << layer_idx;
    p_out.resize(len);
    q_out.resize(len);
    check_cuda(cudaMemcpyAsync(p_out.data(), impl_->d_slab_p + len, len * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree copy_layer p");
    check_cuda(cudaMemcpyAsync(q_out.data(), impl_->d_slab_q + len, len * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_tree copy_layer q");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree copy_layer");
}

void CudaLogUpGkrTree::begin_layer(uint32_t k) {
    ARCHZKP_CHECK(k >= 1U && k < impl_->ell);
    auto& ctx = iop_ctx();
    if (impl_->deferred_source && k >= impl_->slab_max_layer) {
        // The upper slab is consumed in layer order. Release it before allocating
        // lower-layer scratch and binding any borrowed source columns.
        const uint32_t first_uncached_layer = impl_->slab_max_layer + 1U;
        const uint32_t target_layer = impl_->ell - 1U - impl_->rebuilt;
        impl_->upper_slab.reset();
        DualStreamGuard sync_on_error{ctx};
        impl_->init_source(*impl_->deferred_source, impl_->source_mode, kLogUpTreeHeadroom, ctx);
        if (first_uncached_layer <= target_layer) {
            impl_->slab_max_layer = target_layer;
            impl_->build_slab(first_uncached_layer, "cached tree", ctx);
        }
        impl_->deferred_source.reset();
        sync_on_error.active = false;
    }
    impl_->active_k = k;
    const size_t half = size_t(1) << k;
    impl_->cur_len = half;
    impl_->cur_in_slab_or_strip = true;
    impl_->has_tau = false;

    if (k + 1U <= impl_->slab_max_layer) {
        impl_->setup_phase_a_layer_ptrs(k);
        impl_->active_is_phase_b = false;
        impl_->active_leaf_depth = 0U;
        impl_->active_stream_rounds = 1U;
        impl_->active_strip_elems = 0ULL;
        impl_->active_is_unit_p = false;
        impl_->active_is_unit_fp = false;
        impl_->bottom_cached_in_strip = false;
        const size_t base = size_t(1) << (k + 1U);
        impl_->slab_p0 = impl_->d_slab_p + base;
        impl_->slab_q0 = impl_->d_slab_q + base;
        impl_->slab_p1 = impl_->d_slab_p + base + half;
        impl_->slab_q1 = impl_->d_slab_q + base + half;
    } else {
        impl_->active_is_phase_b = true;
        const bool is_bottom = (k + 1U == impl_->ell);
        impl_->active_is_unit_p = is_bottom && impl_->src_bundle.is_unit_p;
        impl_->active_is_unit_fp = is_bottom && impl_->src_bundle.is_unit_fp_fast;
        impl_->setup_phase_b_layer_ptrs(k);

        if (impl_->active_stream_rounds == 1U &&
            !(is_bottom && impl_->active_is_unit_fp) &&
            half <= impl_->active_strip_elems) {
            impl_->bottom_cached_in_strip = true;
            impl_->materialize_phase_b_strip(0ULL, half, ctx);
        } else {
            impl_->bottom_cached_in_strip = false;
        }
    }
}

void CudaLogUpGkrTree::begin_layer_with_tau(uint32_t k, std::span<const ExtField> r_cur) {
    ARCHZKP_CHECK(r_cur.size() == k);
    begin_layer(k);
    auto& ctx = iop_ctx();
    ctx.ensure_tau_cap(k);
    check_cuda(cudaMemcpyAsync(ctx.d_tau, r_cur.data(), k * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_tau");
    impl_->has_tau = true;
}

void CudaLogUpGkrTree::eval_layer_round(uint32_t r,
                                        std::span<const ExtField> eq_lo,
                                        std::span<const ExtField> eq_hi,
                                        ExtField lambda_k,
                                        std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k);
    auto& ctx = iop_ctx();
    const size_t half = impl_->cur_len >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi) && n_lo * n_hi == half);

    ctx.ensure_eq_bufs(n_lo, n_hi);
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), n_hi * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_hi");

    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, evals_out);
}

void CudaLogUpGkrTree::eval_layer_round_gpu_eq(uint32_t r,
                                               ExtField lambda_k,
                                               std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k && impl_->has_tau);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->active_k - 1U - r;
    const uint32_t m_lo = rem / 2U;
    const uint32_t m_hi = rem - m_lo;
    const size_t n_lo = size_t(1) << m_lo;
    const size_t n_hi = size_t(1) << m_hi;

    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(ctx.d_tau + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);

    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, evals_out);
}

void CudaLogUpGkrTree::fold_layer_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->active_k);
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);

    // Phase-B streamed rounds r < active_stream_rounds
    if (impl_->active_is_phase_b && r < impl_->active_stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->active_stream_rounds) {
            impl_->cur_len = nh;
            return;
        }
        const uint32_t S = impl_->active_stream_rounds;
        // Final streamed round r == S - 1: materialize d_cur_* of length nh = half_k >> S!
        if (S == 1U && impl_->active_leaf_depth == 0U && impl_->active_is_unit_fp) {
            const uint64_t half_elems = impl_->num_rows >> 1;
            if (!impl_->src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, nh, impl_->src_bundle.gamma, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_fold_unit_fp_kernel");
            } else {
                const size_t pair_cap = impl_->active_strip_elems >> 1;
                const size_t num_strips = (nh + pair_cap - 1ULL) / pair_cap;
                const size_t max_elem_take = 2ULL * std::min(pair_cap, nh);
                impl_->src_bundle.ensure_multi_strip_cap(2U, max_elem_take);
                check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "gkr fold_fp rec init comp0");
                check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "gkr fold_fp rec init comp1");
                DualStreamGuard ds_guard{ctx};

                std::array<PreparedLogUpStrip, 2> prep{};
                {
                    const size_t pt0 = std::min(pair_cap, nh);
                    check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U),
                               "gkr fold_fp wait init comp0");
                    prep[0] = impl_->src_bundle.prefetch_multi_strip(
                        half_elems, 2U, 0ULL, 2ULL * pt0, 0U, ctx.copy_stream, ctx);
                    check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "gkr fold_fp rec h2d0");
                }

                for (size_t s = 0ULL; s < num_strips; ++s) {
                    const uint32_t cur = static_cast<uint32_t>(s & 1ULL);
                    const uint32_t nxt = cur ^ 1U;
                    const size_t pair_off = s * pair_cap;
                    const size_t pair_take = std::min(pair_cap, nh - pair_off);
                    const uint64_t elem_off = 2ULL * pair_off;
                    const unsigned blocks = static_cast<unsigned>(
                        std::min<size_t>((pair_take + 255ULL) / 256ULL, 65535ULL));

                    check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr fold_fp wait h2d");
                    logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        prep[cur].val_devs[0], half_elems, elem_off, pair_take, impl_->src_bundle.gamma, gamma_r,
                        impl_->d_cur_q0 + pair_off, impl_->d_cur_q1 + pair_off);
                    check_cuda(cudaGetLastError(), "gkr stream bottom_r0_fold_unit_fp_kernel");
                    check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr fold_fp rec comp");

                    if (s + 1ULL < num_strips) {
                        const size_t n_pair_off = (s + 1ULL) * pair_cap;
                        const size_t n_pair_take = std::min(pair_cap, nh - n_pair_off);
                        check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U),
                                   "gkr fold_fp wait comp");
                        prep[nxt] = impl_->src_bundle.prefetch_multi_strip(
                            half_elems, 2U, 2ULL * n_pair_off, 2ULL * n_pair_take, nxt, ctx.copy_stream, ctx);
                        check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "gkr fold_fp rec h2d");
                    }
                }
                ds_guard.active = false;
            }
            impl_->cur_len = nh;
            impl_->cur_in_slab_or_strip = false;
            return;
        }

        if (S == 1U && impl_->bottom_cached_in_strip) {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (impl_->active_is_unit_p) {
                logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    impl_->d_strip_q0, impl_->d_strip_q1, nh, gamma_r, impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "gkr_tree cached r0 fold2");
            } else {
                logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                    nh, gamma_r, impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "gkr_tree cached r0 fold4");
            }
            impl_->cur_len = nh;
            impl_->cur_in_slab_or_strip = false;
            return;
        }

        // Fused zero-strip-traffic multi-round fold for resident/compact unit_fp at leaf_depth == 0 (S >= 2) & leaf_depth == 1 (S >= 1)!
        if (!impl_->src_bundle.any_streamed) {
            if (impl_->active_leaf_depth == 0U && impl_->active_is_unit_fp && S >= 2U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
                const uint64_t half_elems = impl_->num_rows >> 1;
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_bottom_fold_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, nh, S, ctx.d_fold_w, impl_->src_bundle.gamma,
                    impl_->d_cur_q0, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_fold_multi_unit_fp_kernel");
                impl_->cur_len = nh;
                impl_->cur_in_slab_or_strip = false;
                return;
            }
            if (impl_->active_leaf_depth == 1U && impl_->src_bundle.is_unit_fp_fast) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
                const uint64_t half_k = 1ULL << impl_->active_k;
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_d1_fold_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_k, nh, S, ctx.d_fold_w, impl_->src_bundle.gamma_pows,
                    impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_d1_fold_multi_unit_fp_kernel");
                impl_->cur_len = nh;
                impl_->cur_in_slab_or_strip = false;
                return;
            }
        }

        if (S >= 2U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
        }
        const size_t out_cap = std::max<size_t>(1ULL, impl_->active_strip_elems >> S);
        const size_t num_strips = (nh + out_cap - 1ULL) / out_cap;

        auto launch_fold_strip = [&](size_t out_off, size_t out_take) {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((out_take + 255ULL) / 256ULL, 65535ULL));
            if (S == 1U) {
                if (impl_->active_is_unit_p) {
                    logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_q0, impl_->d_strip_q1, out_take, gamma_r,
                        impl_->d_cur_q0 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold2");
                } else {
                    logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                        out_take, gamma_r,
                        impl_->d_cur_p0 + out_off, impl_->d_cur_q0 + out_off,
                        impl_->d_cur_p1 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold4");
                }
            } else {
                if (impl_->active_is_unit_p) {
                    logup_gkr_fold_multi2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_q0, impl_->d_strip_q1, out_take, S, ctx.d_fold_w,
                        impl_->d_cur_q0 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold_multi2");
                } else {
                    logup_gkr_fold_multi4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        impl_->d_strip_p0, impl_->d_strip_q0, impl_->d_strip_p1, impl_->d_strip_q1,
                        out_take, S, ctx.d_fold_w,
                        impl_->d_cur_p0 + out_off, impl_->d_cur_q0 + out_off,
                        impl_->d_cur_p1 + out_off, impl_->d_cur_q1 + out_off);
                    check_cuda(cudaGetLastError(), "gkr_tree stream fold_multi4");
                }
            }
        };

        if (!impl_->src_bundle.any_streamed || num_strips <= 1ULL) {
            for (size_t out_off = 0; out_off < nh; out_off += out_cap) {
                const size_t out_take = std::min(out_cap, nh - out_off);
                const size_t elem_take = out_take << S;
                const uint64_t elem_off = static_cast<uint64_t>(out_off) << S;
                impl_->materialize_phase_b_strip(elem_off, elem_take, ctx);
                launch_fold_strip(out_off, out_take);
            }
        } else {
            const uint64_t mat_stride = 1ULL << impl_->active_k;
            const uint32_t mat_stripes = 1U << (impl_->active_leaf_depth + 1U);
            const size_t max_elem_take = std::min(out_cap, nh) << S;
            impl_->src_bundle.ensure_multi_strip_cap(mat_stripes, max_elem_take);

            check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "gkr pb_fold rec init comp0");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "gkr pb_fold rec init comp1");
            DualStreamGuard ds_guard{ctx};

            std::array<PreparedLogUpStrip, 2> prep{};
            {
                const size_t ot0 = std::min(out_cap, nh);
                check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[0], 0U),
                           "gkr pb_fold wait init comp0");
                prep[0] = impl_->src_bundle.prefetch_multi_strip(
                    mat_stride, mat_stripes, 0ULL, ot0 << S, 0U, ctx.copy_stream, ctx);
                check_cuda(cudaEventRecord(ctx.ev_h2d_done[0], ctx.copy_stream), "gkr pb_fold rec h2d0");
            }

            for (size_t s = 0ULL; s < num_strips; ++s) {
                const uint32_t cur = static_cast<uint32_t>(s & 1ULL);
                const uint32_t nxt = cur ^ 1U;
                const size_t out_off = s * out_cap;
                const size_t out_take = std::min(out_cap, nh - out_off);

                check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr pb_fold wait h2d");
                impl_->materialize_phase_b_strip_prepared(prep[cur], ctx);
                check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr pb_fold rec comp");
                launch_fold_strip(out_off, out_take);

                if (s + 1ULL < num_strips) {
                    const size_t n_out_off = (s + 1ULL) * out_cap;
                    const size_t n_out_take = std::min(out_cap, nh - n_out_off);
                    check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[nxt], 0U),
                               "gkr pb_fold wait comp");
                    prep[nxt] = impl_->src_bundle.prefetch_multi_strip(
                        mat_stride, mat_stripes, static_cast<uint64_t>(n_out_off) << S, n_out_take << S,
                        nxt, ctx.copy_stream, ctx);
                    check_cuda(cudaEventRecord(ctx.ev_h2d_done[nxt], ctx.copy_stream), "gkr pb_fold rec h2d");
                }
            }
            ds_guard.active = false;
        }
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Phase-A round 0 (from slab -> d_cur)
    if (r == 0U) {
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->slab_p0, impl_->slab_q0, impl_->slab_p1, impl_->slab_q1,
            nh, gamma_r, impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
        check_cuda(cudaGetLastError(), "gkr_tree phase_a r0 fold4");
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Resident ping-pong fold in HBM3e (ZERO malloc/free!)
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    if (impl_->active_is_unit_p) {
        logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_cur_q0, impl_->d_cur_q1, nh, gamma_r, impl_->d_nxt_q0, impl_->d_nxt_q1);
        check_cuda(cudaGetLastError(), "gkr_tree fold2_kernel");
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
        std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    } else {
        logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1,
            nh, gamma_r, impl_->d_nxt_p0, impl_->d_nxt_q0, impl_->d_nxt_p1, impl_->d_nxt_q1);
        check_cuda(cudaGetLastError(), "gkr_tree fold4_kernel");
        std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
        std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
        std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    }
    impl_->cur_len = nh;
}

void CudaLogUpGkrTree::download_active_layer(std::vector<ExtField>& p0_out,
                                             std::vector<ExtField>& q0_out,
                                             std::vector<ExtField>& p1_out,
                                             std::vector<ExtField>& q1_out) {
    auto& ctx = iop_ctx();
    const size_t n = impl_->cur_len;
    ARCHZKP_CHECK(n >= 1 && !impl_->cur_in_slab_or_strip);
    q0_out.resize(n);
    q1_out.resize(n);
    if (impl_->active_is_unit_p) {
        p0_out.assign(n, ExtField::one());
        p1_out.assign(n, ExtField::one());
        check_cuda(cudaMemcpyAsync(q0_out.data(), impl_->d_cur_q0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q0");
        check_cuda(cudaMemcpyAsync(q1_out.data(), impl_->d_cur_q1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q1");
    } else {
        p0_out.resize(n);
        p1_out.resize(n);
        check_cuda(cudaMemcpyAsync(p0_out.data(), impl_->d_cur_p0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl p0");
        check_cuda(cudaMemcpyAsync(q0_out.data(), impl_->d_cur_q0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q0");
        check_cuda(cudaMemcpyAsync(p1_out.data(), impl_->d_cur_p1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl p1");
        check_cuda(cudaMemcpyAsync(q1_out.data(), impl_->d_cur_q1, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q1");
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr download_active_layer");
}

std::array<ExtField, 4> CudaLogUpGkrTree::finish_layer() {
    ARCHZKP_CHECK(impl_->cur_len == 1 && !impl_->cur_in_slab_or_strip);
    auto& ctx = iop_ctx();
    if (impl_->active_is_unit_p) {
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q0");
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q1");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin unit_p");
        return {ExtField::one(), ctx.h_scalar_out[1], ExtField::one(), ctx.h_scalar_out[3]};
    }
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_p0, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin p0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin q0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[2], impl_->d_cur_p1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin p1");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy fin q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2], ctx.h_scalar_out[3]};
}

// ============================================================================
// Standalone Per-Layer GPU-Resident LogUp-GKR Session
// ============================================================================

struct CudaLogUpGkrLayerSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1;
    DeviceBuf<ExtField> d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1;
};

CudaLogUpGkrLayerSession::CudaLogUpGkrLayerSession(std::span<const ExtField> p0,
                                                   std::span<const ExtField> q0,
                                                   std::span<const ExtField> p1,
                                                   std::span<const ExtField> q1)
    : impl_(new Impl()) {
    const size_t n = p0.size();
    ARCHZKP_CHECK(n >= 2 && is_pow2_u64(n) && q0.size() == n && p1.size() == n && q1.size() == n);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    impl_->cur_len = n;
    impl_->d_cur_p0.alloc(n, "malloc gkr_sess p0");
    impl_->d_cur_q0.alloc(n, "malloc gkr_sess q0");
    impl_->d_cur_p1.alloc(n, "malloc gkr_sess p1");
    impl_->d_cur_q1.alloc(n, "malloc gkr_sess q1");
    ctx.upload_host_to_dev(impl_->d_cur_p0.get(), p0.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_q0.get(), q0.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_p1.get(), p1.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_q1.get(), q1.data(), n * sizeof(ExtField), false);

    const size_t nh = n >> 1;
    impl_->d_nxt_p0.alloc(nh, "malloc gkr_sess nxt p0");
    impl_->d_nxt_q0.alloc(nh, "malloc gkr_sess nxt q0");
    impl_->d_nxt_p1.alloc(nh, "malloc gkr_sess nxt p1");
    impl_->d_nxt_q1.alloc(nh, "malloc gkr_sess nxt q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_sess init");
}

CudaLogUpGkrLayerSession::~CudaLogUpGkrLayerSession() {
    delete impl_;
}

void CudaLogUpGkrLayerSession::eval_round(std::span<const ExtField> eq_lo,
                                          std::span<const ExtField> eq_hi,
                                          ExtField lambda_k,
                                          std::array<ExtField, 3>& evals_out) {
    auto& ctx = iop_ctx();
    const size_t half = impl_->cur_len >> 1;
    ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()) && eq_lo.size() * eq_hi.size() == half);
    const uint32_t log2_n_lo = log2_exact_u64(eq_lo.size());
    const size_t lo_mask = eq_lo.size() - 1ULL;

    ctx.ensure_eq_bufs(eq_lo.size(), eq_hi.size());
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_hi");

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (half + 255ULL) / 256ULL));
    ExtField* out = num_blocks == 1U ? ctx.d_out4 : ctx.d_bout;
    logup_gkr_round_evals_kernel<<<num_blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, half, lambda_k, out);
    check_cuda(cudaGetLastError(), "gkr_sess round_evals_kernel");
    if (num_blocks > 1U) {
        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, num_blocks, ctx.d_out4);
        check_cuda(cudaGetLastError(), "gkr_sess reduce3");
    }
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy gkr_sess out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_sess eval");

    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaLogUpGkrLayerSession::fold_round(ExtField gamma_r) {
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        nh, gamma_r,
        impl_->d_nxt_p0.get(), impl_->d_nxt_q0.get(), impl_->d_nxt_p1.get(), impl_->d_nxt_q1.get());
    check_cuda(cudaGetLastError(), "gkr_sess fold4_kernel");

    std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
    std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
    std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
    std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    impl_->cur_len = nh;
}

std::array<ExtField, 4> CudaLogUpGkrLayerSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_p0.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess p0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess q0");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[2], impl_->d_cur_p1.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess p1");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy sess q1");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync sess endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2], ctx.h_scalar_out[3]};
}

// ============================================================================
// GPU LogUp* Pushforward Accumulator (Zero-Copy Cache + Pinned Staging)
// ============================================================================

static bool logup_star_accumulate_pushforward_batch(
    std::span<const GpuLogUpStarPushInput> inputs, std::span<ExtField> m_push_inout,
    std::span<const CompactFpRange> compact1 = {}, std::span<const CompactFpRange> compact2 = {}) {
    if (inputs.empty()) return true;
    ARCHZKP_CHECK(compact1.empty() || compact1.size() == inputs.size());
    ARCHZKP_CHECK(compact2.empty() || compact2.size() == inputs.size());
    auto count = [](std::span<const CompactFpRange> compact, size_t i, std::span<const Fp> dense) {
        return compact.empty() || compact[i].source == nullptr ? dense.size() : compact[i].elem_count;
    };
    const size_t table_size = m_push_inout.size();
    ARCHZKP_CHECK(table_size >= 1ULL && table_size <= (1ULL << 30));

    auto& ctx = iop_ctx();
    ctx.ensure_init();

    size_t total_n = 0ULL;
    size_t max_n = 0ULL;
    bool any_idx2 = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& inp = inputs[i];
        const size_t n = count(compact1, i, inp.idx1_fp);
        if (n == 0ULL) continue;
        const bool has_idx2 = count(compact2, i, inp.idx2_fp) != 0;
        ARCHZKP_CHECK(!has_idx2 || count(compact2, i, inp.idx2_fp) == n);
        ARCHZKP_CHECK(is_pow2_u64(inp.eq_lo.size()) && is_pow2_u64(inp.eq_hi.size()));
        ARCHZKP_CHECK(inp.eq_lo.size() * inp.eq_hi.size() >= n);
        total_n += n;
        max_n = std::max(max_n, n);
        any_idx2 = any_idx2 || has_idx2;
    }
    if (total_n == 0ULL) return true;

    const size_t alloc_chunk = std::min<size_t>(max_n, 1ULL << (compact1.empty() ? 24U : 22U));

    const uint64_t free_vram = cuda_iop_effective_free_vram_bytes();
    const uint64_t work_reserve = static_cast<uint64_t>(alloc_chunk) * sizeof(Fp) * (any_idx2 ? 2ULL : 1ULL) +
                                  (256ULL << 20);

    if (!compact1.empty() && free_vram < work_reserve + table_size * sizeof(ExtField)) return false;

    // Choose power-of-2 L2-resident replica count R in [1..32] targeting <= 38 MiB (fits inside Hopper 50 MiB L2!).
    // Each replica uses 36 B/entry (3*8B lo + 3*4B hi); 2^19 -> R=2 (36 MiB), 2^18 -> R=4 (36 MiB), 2^16 -> R=8 (18 MiB).
    uint32_t num_replicas = 1U;
    constexpr uint64_t kL2ReplicaBudget = 38ULL << 20;
    const uint64_t per_replica_bytes = 36ULL * static_cast<uint64_t>(table_size);
    while (num_replicas < 32U && (static_cast<uint64_t>(num_replicas) * 2ULL) * per_replica_bytes <= kL2ReplicaBudget) {
        num_replicas <<= 1U;
    }
    const uint64_t l2_total_bytes =
        static_cast<uint64_t>(num_replicas) * per_replica_bytes + static_cast<uint64_t>(table_size) * sizeof(ExtField);
    const bool use_l2_carry = (total_n <= 0xFFFFFFFEULL) && (free_vram >= l2_total_bytes + work_reserve);

    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_star d_oob");
    DeviceBuf<Fp> d_idx1;
    DeviceBuf<Fp> d_idx2;
    std::vector<ExtField> h_eq_scaled;
    auto load = [&](Fp* dst, std::span<const Fp> dense, std::span<const CompactFpRange> compact,
                    size_t i, size_t off, size_t take) {
        if (!compact.empty() && compact[i].source != nullptr) {
            ARCHZKP_CHECK(compact[i].row_elems == 0);
            if (!cuda_decode_compact_fp_range(*compact[i].source, compact[i].elem_offset + off,
                                              take, dst, ctx.stream)) {
                check_cuda(cudaStreamSynchronize(ctx.stream), "logup star compact decode fallback");
                return false;
            }
        } else {
            ctx.upload_host_to_dev(dst, dense.data() + off, take * sizeof(Fp), false);
        }
        return true;
    };

    if (use_l2_carry) {
        const size_t acc_elems = static_cast<size_t>(num_replicas) * table_size * 3ULL;
        DeviceBuf<unsigned long long> d_lo(acc_elems, "malloc lu_star d_lo");
        DeviceBuf<unsigned int> d_hi(acc_elems, "malloc lu_star d_hi");
        DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush_l2");
        check_cuda(cudaMemsetAsync(d_lo.get(), 0, acc_elems * sizeof(unsigned long long), ctx.stream),
                   "memset lu_star d_lo");
        check_cuda(cudaMemsetAsync(d_hi.get(), 0, acc_elems * sizeof(unsigned int), ctx.stream),
                   "memset lu_star d_hi");
        ctx.upload_host_to_dev(d_mpush.get(), m_push_inout.data(), table_size * sizeof(ExtField), false);

        const uint32_t replica_mask = num_replicas - 1U;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& inp = inputs[i];
            const size_t n = count(compact1, i, inp.idx1_fp);
            if (n == 0ULL) continue;
            const bool has_idx2 = count(compact2, i, inp.idx2_fp) != 0;
            const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
            const size_t lo_mask = inp.eq_lo.size() - 1ULL;

            ctx.ensure_eq_bufs(inp.eq_lo.size(), inp.eq_hi.size());
            if (inp.eq_hi.size() <= inp.eq_lo.size()) {
                h_eq_scaled.resize(inp.eq_hi.size());
                for (size_t j = 0ULL; j < inp.eq_hi.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_hi[j] * inp.beta;
                }
                ctx.upload_host_to_dev(ctx.d_eq_lo, inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), false);
                ctx.upload_host_to_dev(ctx.d_eq_hi, h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), false);
            } else {
                h_eq_scaled.resize(inp.eq_lo.size());
                for (size_t j = 0ULL; j < inp.eq_lo.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_lo[j] * inp.beta;
                }
                ctx.upload_host_to_dev(ctx.d_eq_lo, h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), false);
                ctx.upload_host_to_dev(ctx.d_eq_hi, inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), false);
            }

            const Fp* c1 = ctx.lookup_cached_dev_ptr(inp.idx1_fp.data(), inp.idx1_fp.size());
            const Fp* c2 = has_idx2 ? ctx.lookup_cached_dev_ptr(inp.idx2_fp.data(), inp.idx2_fp.size()) : nullptr;
            if (c1 != nullptr && (!has_idx2 || c2 != nullptr)) {
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + 255ULL) / 256ULL, 4096ULL));
                logup_star_pushforward_l2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    c1, inp.scale1, inp.shift, c2, inp.scale2,
                    ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, 0ULL, n,
                    static_cast<uint64_t>(table_size), replica_mask, d_lo.get(), d_hi.get(), ctx.d_pole);
                check_cuda(cudaGetLastError(), "logup_star_pushforward_l2_kernel");
            } else {
                if (c1 == nullptr) d_idx1.ensure(alloc_chunk, "malloc lu_star d_idx1");
                if (has_idx2 && c2 == nullptr) d_idx2.ensure(alloc_chunk, "malloc lu_star d_idx2");
                for (size_t off = 0ULL; off < n; off += alloc_chunk) {
                    const size_t take = std::min(alloc_chunk, n - off);
                    const Fp* p1 = (c1 != nullptr) ? (c1 + off) : d_idx1.get();
                    if (c1 == nullptr) {
                        if (!load(d_idx1.get(), inp.idx1_fp, compact1, i, off, take)) return false;
                    }
                    const Fp* p2 = nullptr;
                    if (has_idx2) {
                        p2 = (c2 != nullptr) ? (c2 + off) : d_idx2.get();
                        if (c2 == nullptr) {
                            if (!load(d_idx2.get(), inp.idx2_fp, compact2, i, off, take)) return false;
                        }
                    }
                    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
                    logup_star_pushforward_l2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                        p1, inp.scale1, inp.shift, p2, inp.scale2,
                        ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                        static_cast<uint64_t>(table_size), replica_mask, d_lo.get(), d_hi.get(), ctx.d_pole);
                    check_cuda(cudaGetLastError(), "logup_star_pushforward_l2_kernel");
                }
            }
        }

        const unsigned red_blocks = static_cast<unsigned>(std::min<size_t>((table_size + 255ULL) / 256ULL, 4096ULL));
        reduce_pushforward_carry_replicas_kernel<<<red_blocks, 256, 0, ctx.stream>>>(
            d_lo.get(), d_hi.get(), static_cast<uint64_t>(table_size), num_replicas, d_mpush.get());
        check_cuda(cudaGetLastError(), "reduce_pushforward_carry_replicas_kernel");

        check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_star D2H oob");
        check_cuda(cudaMemcpyAsync(m_push_inout.data(), d_mpush.get(),
                                   table_size * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy lu_star D2H m_push");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star l2_carry");
        if (*ctx.h_pole_out != 0U) {
            throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
        }
        return true;
    }

    // Low-VRAM fallback: single-table atomic accumulation
    DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush");
    ctx.upload_host_to_dev(d_mpush.get(), m_push_inout.data(), table_size * sizeof(ExtField), false);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& inp = inputs[i];
        const size_t n = count(compact1, i, inp.idx1_fp);
        if (n == 0ULL) continue;
        const bool has_idx2 = count(compact2, i, inp.idx2_fp) != 0;
        const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
        const size_t lo_mask = inp.eq_lo.size() - 1ULL;

        ctx.ensure_eq_bufs(inp.eq_lo.size(), inp.eq_hi.size());
        ctx.upload_host_to_dev(ctx.d_eq_lo, inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), false);

        const Fp* c1 = ctx.lookup_cached_dev_ptr(inp.idx1_fp.data(), inp.idx1_fp.size());
        const Fp* c2 = has_idx2 ? ctx.lookup_cached_dev_ptr(inp.idx2_fp.data(), inp.idx2_fp.size()) : nullptr;
        if (c1 == nullptr) d_idx1.ensure(alloc_chunk, "malloc lu_star d_idx1");
        if (has_idx2 && c2 == nullptr) d_idx2.ensure(alloc_chunk, "malloc lu_star d_idx2");

        for (size_t off = 0ULL; off < n; off += alloc_chunk) {
            const size_t take = std::min(alloc_chunk, n - off);
            const Fp* p1 = (c1 != nullptr) ? (c1 + off) : d_idx1.get();
            if (c1 == nullptr) {
                if (!load(d_idx1.get(), inp.idx1_fp, compact1, i, off, take)) return false;
            }
            const Fp* p2 = nullptr;
            if (has_idx2) {
                p2 = (c2 != nullptr) ? (c2 + off) : d_idx2.get();
                if (c2 == nullptr) {
                    if (!load(d_idx2.get(), inp.idx2_fp, compact2, i, off, take)) return false;
                }
            }
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
            logup_star_pushforward_kernel<<<blocks, 256, 0, ctx.stream>>>(
                p1, inp.scale1, inp.shift, p2, inp.scale2,
                ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                inp.beta, static_cast<uint64_t>(table_size), d_mpush.get(), ctx.d_pole);
            check_cuda(cudaGetLastError(), "logup_star_pushforward_kernel");
        }
    }

    check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H oob");
    check_cuda(cudaMemcpyAsync(m_push_inout.data(), d_mpush.get(),
                               table_size * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H m_push");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star atomic");
    if (*ctx.h_pole_out != 0U) {
        throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
    }
    return true;
}

void cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput> inputs,
                                                  std::span<ExtField> m_push_inout) {
    (void)logup_star_accumulate_pushforward_batch(inputs, m_push_inout);
}

bool cuda_logup_star_accumulate_compact_pushforward(
    std::span<const GpuLogUpStarPushInput> inputs, std::span<const CompactFpRange> compact1,
    std::span<const CompactFpRange> compact2, std::span<ExtField> m_push_inout) {
    return logup_star_accumulate_pushforward_batch(inputs, m_push_inout, compact1, compact2);
}

void cuda_logup_star_accumulate_pushforward(std::span<const Fp> idx1_fp,
                                            Fp scale1,
                                            Fp shift,
                                            std::span<const Fp> idx2_fp,
                                            Fp scale2,
                                            std::span<const ExtField> eq_lo,
                                            std::span<const ExtField> eq_hi,
                                            ExtField beta,
                                            std::span<ExtField> m_push_inout) {
    GpuLogUpStarPushInput one;
    one.idx1_fp = idx1_fp;
    one.scale1 = scale1;
    one.shift = shift;
    one.idx2_fp = idx2_fp;
    one.scale2 = scale2;
    one.eq_lo = eq_lo;
    one.eq_hi = eq_hi;
    one.beta = beta;
    cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput>(&one, 1ULL), m_push_inout);
}

// ============================================================================
// Stateless & Legacy Jagged Sum-Check Helpers
// ============================================================================

void cuda_jagged_sc_round0_eval_chunk(std::span<const Fp> d_fp,
                                      std::span<const ExtField> w_ext,
                                      std::array<ExtField, 3>& evals_out) {
    const size_t len = d_fp.size();
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    const size_t pairs = (len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));

    DeviceBuf<Fp> d_d(len, "malloc jag_r0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_r0 w_ext");
    ctx.upload_host_to_dev(d_d.get(), d_fp.data(), len * sizeof(Fp), false);
    ctx.upload_host_to_dev(d_w.get(), w_ext.data(), len * sizeof(ExtField), false);

    jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(d_d.get(), d_w.get(), len, pairs, ctx.d_bout);
    check_cuda(cudaGetLastError(), "jagged_sc_eval_fp_ext_kernel");
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_r0 reduce3");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_r0 out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_r0");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void cuda_jagged_sc_fold0_chunk(std::span<const Fp> d_fp,
                                std::span<const ExtField> w_ext,
                                ExtField gamma0,
                                std::span<ExtField> d_out,
                                std::span<ExtField> w_out) {
    const size_t len = d_fp.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len && d_out.size() == pairs && w_out.size() == pairs);
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    DeviceBuf<Fp> d_d(len, "malloc jag_f0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_f0 w_ext");
    DeviceBuf<ExtField> d_do(pairs, "malloc jag_f0 d_out");
    DeviceBuf<ExtField> d_wo(pairs, "malloc jag_f0 w_out");
    ctx.upload_host_to_dev(d_d.get(), d_fp.data(), len * sizeof(Fp), false);
    ctx.upload_host_to_dev(d_w.get(), w_ext.data(), len * sizeof(ExtField), false);

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        d_d.get(), d_w.get(), len, pairs, gamma0, d_do.get(), d_wo.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_fp_ext_kernel");

    check_cuda(cudaMemcpyAsync(d_out.data(), d_do.get(), pairs * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_f0 d_out");
    check_cuda(cudaMemcpyAsync(w_out.data(), d_wo.get(), pairs * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_f0 w_out");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_f0");
}

struct CudaJaggedSumCheckSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_d, d_cur_w;
    DeviceBuf<ExtField> d_nxt_d, d_nxt_w;
};

uint64_t CudaJaggedSumCheckSession::estimate_vram_bytes(size_t active_len) noexcept {
    const uint64_t cur_bytes = 2ULL * static_cast<uint64_t>(active_len) * sizeof(ExtField);
    const uint64_t nxt_bytes = 2ULL * static_cast<uint64_t>((active_len + 1ULL) >> 1) * sizeof(ExtField);
    return cur_bytes + nxt_bytes + (512ULL << 20);
}

CudaJaggedSumCheckSession::CudaJaggedSumCheckSession(std::span<const ExtField> d_init,
                                                     std::span<const ExtField> w_init)
    : impl_(new Impl()) {
    const size_t n = d_init.size();
    ARCHZKP_CHECK(n >= 1ULL && w_init.size() == n);
    auto& ctx = iop_ctx();
    ctx.ensure_init();
    impl_->cur_len = n;
    impl_->d_cur_d.alloc(n, "malloc jag_sess d_cur_d");
    impl_->d_cur_w.alloc(n, "malloc jag_sess d_cur_w");
    ctx.upload_host_to_dev(impl_->d_cur_d.get(), d_init.data(), n * sizeof(ExtField), false);
    ctx.upload_host_to_dev(impl_->d_cur_w.get(), w_init.data(), n * sizeof(ExtField), false);
    const size_t pairs = (n + 1ULL) >> 1;
    impl_->d_nxt_d.alloc(pairs, "malloc jag_sess d_nxt_d");
    impl_->d_nxt_w.alloc(pairs, "malloc jag_sess d_nxt_w");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess init");
}

CudaJaggedSumCheckSession::~CudaJaggedSumCheckSession() {
    delete impl_;
}

void CudaJaggedSumCheckSession::eval_round(std::array<ExtField, 3>& evals_out) {
    auto& ctx = iop_ctx();
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, ctx.d_bout);
    check_cuda(cudaGetLastError(), "jagged_sc_eval_ext_ext_kernel");
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_sess reduce3");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess eval");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaJaggedSumCheckSession::fold_round(ExtField gamma_r) {
    auto& ctx = iop_ctx();
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, gamma_r,
        impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_ext_ext_kernel");
    std::swap(impl_->d_cur_d, impl_->d_nxt_d);
    std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    impl_->cur_len = pairs;
}

std::pair<ExtField, ExtField> CudaJaggedSumCheckSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_d.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess d_end");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_w.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy jag_sess w_end");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_sess endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

// ============================================================================
// Factored-Kronecker Jagged Reduction Session
// ============================================================================

namespace {

__global__ __launch_bounds__(256) void jagged_unpack_fp_kernel(
    const uint8_t* __restrict__ src, uint8_t mode, size_t count, Fp* __restrict__ dst) {
    const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = start; i < count; i += stride) {
        const uint64_t v = mode == 3U ? reinterpret_cast<const uint16_t*>(src)[i] : src[i];
        dst[i] = Fp::from_raw_unchecked(mode == 2U ? v << 12U : v);
    }
}

}  // namespace

struct CudaJaggedReductionSession::Impl {
    static constexpr size_t kChunkElems = 1ULL << 25;
    static constexpr size_t kMinChunkElems = 1ULL << 20;
    static constexpr size_t kCpuTailThresh = 2048ULL;
    static constexpr size_t kFoldPrefixElems = 1ULL << 18;
    static constexpr uint64_t kHeadroom = 256ULL << 20;
    static constexpr uint64_t kLargeDomainVram = 8ULL << 30;
    static constexpr uint64_t kFoldedElemBytes = 2ULL * sizeof(ExtField);
    // Keep plans bounded when two tables folded through four rounds would
    // still exceed 32 GiB. The padded domain alone cannot identify this case.
    static constexpr size_t kLargePackElems = ((32ULL << 30) / kFoldedElemBytes) << 4;

    struct ExecPlan {
        bool valid = false;
        uint32_t stream_rounds = 1U;
        size_t chunk_elems = kChunkElems;
        size_t resident_elems = 0;
        size_t next_elems = 0;
    };

    struct SweepTable {
        std::vector<GpuJaggedActiveTerm> terms;
        std::vector<GpuJaggedSeg> segs;
        std::vector<uint32_t> seg_terms;

        uint64_t size_bytes() const noexcept {
            return terms.size() * sizeof(GpuJaggedActiveTerm) + segs.size() * sizeof(GpuJaggedSeg) +
                   seg_terms.size() * sizeof(uint32_t);
        }
    };

    struct CompactStaging {
        size_t host_bytes = 0;
        size_t max_width = 0;
        size_t num_host_segments = 0;

        size_t bytes_for(size_t chunk) const noexcept {
            return std::min(host_bytes, chunk * max_width) + 7ULL * num_host_segments;
        }
    };

    std::span<const Fp> host_d_fp{};
    const CompactFpRowSource* compact_source = nullptr;
    // Keep the selected device allocations alive even if the source evicts them.
    std::vector<CompactFpRowSource::Segment> compact_segments;
    const Fp* dense_fp_ptr = nullptr;
    const uint8_t* compact_fp_ptr = nullptr;
    uint8_t compact_mode = 0U;
    bool dense_fp_cached = false;
    bool staged_tail_ready = false;
    size_t n_pack = 0ULL;
    size_t chunk_elems = kChunkElems;
    size_t resident_elems = 0;
    size_t next_elems = 0;
    uint32_t ell = 0U;
    uint32_t stream_rounds = 1U;
    size_t cur_len = 0ULL;
    bool cpu_tail_active = false;
    std::array<ExtField, CudaJaggedReductionSession::kMaxStreamRounds> saved_gammas{};

    // Fused next-round evaluation cache (populated during fold_round when r + 1 < ell)
    uint32_t cached_eval_round = UINT32_MAX;
    bool cached_eval_on_host = false;
    std::array<ExtField, 3> cached_eval_host{};
    DeviceBuf<ExtField> d_cached_eval3;  // Session-private 72 B buffer (isolated from global ctx.d_acc3!)

    // Sweep-line partition metadata (100% L1-resident; replaces 768 MiB d_chunk_w!)
    uint32_t num_segs = 0U;
    DeviceBuf<GpuJaggedSeg> d_segs;
    DeviceBuf<uint32_t> d_seg_terms;
    DeviceBuf<GpuJaggedActiveTerm> d_terms;
    DeviceBuf<GpuJaggedSourceSeg> d_source_segs;
    DeviceBuf<uint8_t> d_compact_stage;
    std::vector<GpuJaggedSourceSeg> h_source_segs;

    std::vector<ExtField> h_cur_d;
    std::vector<ExtField> h_cur_w;
    std::vector<ExtField> h_nxt_d;
    std::vector<ExtField> h_nxt_w;

    DeviceBuf<ExtField> d_eq_slab;
    DeviceBuf<Fp> d_dense_fp;
    DeviceBuf<Fp> d_chunk_d[2];
    DeviceBuf<ExtField> d_cur_d;
    DeviceBuf<ExtField> d_cur_w;
    DeviceBuf<ExtField> d_nxt_d;
    DeviceBuf<ExtField> d_nxt_w;

    ~Impl() {
        if (compact_source != nullptr) {
            const DualStreamGuard sync{iop_ctx()};
        }
    }

    static std::array<size_t, 2> staging_elems(size_t n, size_t chunk, size_t resident) noexcept {
        const size_t first = std::min(n - resident, chunk);
        const size_t second = std::min(n - resident - first, chunk);
        return ((resident / chunk) & 1U) == 0U ? std::array{first, second} : std::array{second, first};
    }

    static ExecPlan select_plan(size_t n, uint32_t ell, uint64_t metadata_bytes, uint64_t free_vram,
                                bool cached_fp, bool cached_compact, uint32_t forced_rounds = 0U,
                                bool force_stream = false, const CompactStaging* compact = nullptr) noexcept {
        if (n > kLargePackElems) free_vram = std::min(free_vram, kLargeDomainVram);
        if (n == 0 || ell == 0U || ell >= sizeof(size_t) * 8U || n > (size_t(1) << ell) ||
            free_vram <= kHeadroom) return {};
        const uint64_t budget = free_vram - kHeadroom;
        if (metadata_bytes > budget) return {};
        const uint32_t max_rounds = std::min(ell, kMaxStreamRounds);
        const uint32_t first_round = forced_rounds ? std::min(forced_rounds, max_rounds) : 1U;
        const uint32_t last_round = forced_rounds ? first_round : max_rounds;
        const size_t max_chunk = forced_rounds && n > 1024 && n <= 65536 ? 1024 : std::min(n, kChunkElems);
        const size_t min_chunk = std::min(max_chunk, kMinChunkElems);
        const size_t chunk_alignment = size_t(1) << (max_rounds + 1U);

        for (uint32_t k = first_round; k <= last_round; ++k) {
            const size_t folded = ((n - 1) >> k) + 1;
            if (folded > (budget - metadata_bytes) / kFoldedElemBytes) continue;
            const uint64_t folded_bytes = kFoldedElemBytes * folded;
            const size_t normal_next = k < ell && folded > kCpuTailThresh ? (folded + 1) / 2 : 0;
            // The source and weights are released before the next fold allocates its output.
            const size_t next_avail = static_cast<size_t>((budget - folded_bytes) / kFoldedElemBytes);
            const size_t next = normal_next <= next_avail ? normal_next
                : std::bit_floor(std::min(next_avail, kFoldPrefixElems));
            if (normal_next && next < 2) continue;
            const uint64_t source_budget = budget - folded_bytes - metadata_bytes;
            if (cached_fp || (!force_stream && !cached_compact && compact == nullptr &&
                              n <= source_budget / sizeof(Fp))) {
                return {true, k, max_chunk, n, next};
            }

            for (size_t chunk = max_chunk;;) {
                if (compact != nullptr || cached_compact) {
                    const size_t staged_bytes = compact != nullptr ? compact->bytes_for(chunk) : chunk * sizeof(Fp);
                    if (staged_bytes <= source_budget) return {true, k, chunk, n, next};
                } else {
                    const auto slots = staging_elems(n, chunk, 0);
                    const uint64_t staged_bytes = (slots[0] + slots[1]) * sizeof(Fp);
                    if (staged_bytes <= source_budget) {
                        const size_t chunks = static_cast<size_t>((source_budget - staged_bytes) / (chunk * sizeof(Fp)));
                        const size_t resident = force_stream ? 0 : std::min(chunks, (n - 1) / chunk) * chunk;
                        return {true, k, chunk, resident, next};
                    }
                }
                if (chunk <= min_chunk) break;
                chunk = std::max(min_chunk, (chunk / 2) & ~(chunk_alignment - 1));
            }
        }
        return {};
    }

    SweepTable build_sweep_table(const GpuJaggedWeightPlan& plan) const {
        struct Interval {
            uint64_t beg = 0ULL;
            uint64_t end = 0ULL;
            uint32_t term_idx = 0U;
        };
        SweepTable table;
        auto& h_terms = table.terms;
        std::vector<Interval> intervals;
        std::vector<uint64_t> coords;
        const size_t approx_n = plan.terms_1d.size() + plan.terms_2d.size();
        h_terms.reserve(approx_n);
        intervals.reserve(approx_n);
        coords.reserve(2ULL * approx_n);

        for (const auto& t : plan.terms_1d) {
            if (t.len == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t rem = static_cast<uint64_t>(n_pack) - t.start_offset;
            const uint64_t end = t.start_offset + std::min<uint64_t>(rem, t.len);
            if (end <= t.start_offset) continue;
            const uint32_t tidx = static_cast<uint32_t>(h_terms.size());
            GpuJaggedActiveTerm at{};
            at.start_offset = t.start_offset;
            at.row_len_2d = 0ULL;
            at.lo_mask = t.lo_mask;
            at.eq_off0 = t.eq_lo_off;
            at.eq_off1 = t.eq_hi_off;
            at.eq_off2 = 0ULL;
            at.m_lo = t.m_lo;
            at.is_2d = 0U;
            h_terms.push_back(at);
            intervals.push_back(Interval{t.start_offset, end, tidx});
            coords.push_back(t.start_offset);
            coords.push_back(end);
        }
        for (const auto& t : plan.terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t rem = static_cast<uint64_t>(n_pack) - t.start_offset;
            const uint64_t total_2d =
                (t.num_rows_2d > (rem / t.row_len_2d)) ? rem : (t.num_rows_2d * t.row_len_2d);
            const uint64_t end = t.start_offset + total_2d;
            if (end <= t.start_offset) continue;
            const uint32_t tidx = static_cast<uint32_t>(h_terms.size());
            GpuJaggedActiveTerm at{};
            at.start_offset = t.start_offset;
            at.row_len_2d = t.row_len_2d;
            at.lo_mask = t.clo_mask;
            at.eq_off0 = t.eq_rows_off;
            at.eq_off1 = t.eq_clo_off;
            at.eq_off2 = t.eq_chi_off;
            at.m_lo = t.m_lo;
            at.is_2d = 1U;
            h_terms.push_back(at);
            intervals.push_back(Interval{t.start_offset, end, tidx});
            coords.push_back(t.start_offset);
            coords.push_back(end);
        }

        std::sort(coords.begin(), coords.end());
        coords.erase(std::unique(coords.begin(), coords.end()), coords.end());

        auto& h_segs = table.segs;
        auto& h_seg_terms = table.seg_terms;
        if (coords.size() >= 2ULL) {
            h_segs.reserve(coords.size() - 1ULL);
            for (size_t ci = 0ULL; ci + 1ULL < coords.size(); ++ci) {
                const uint64_t s_beg = coords[ci];
                const uint64_t s_end = coords[ci + 1ULL];
                const uint32_t list_beg = static_cast<uint32_t>(h_seg_terms.size());
                for (const auto& iv : intervals) {
                    if (iv.beg <= s_beg && s_end <= iv.end) {
                        h_seg_terms.push_back(iv.term_idx);
                    }
                }
                const uint32_t list_end = static_cast<uint32_t>(h_seg_terms.size());
                if (list_end > list_beg) {
                    h_segs.push_back(GpuJaggedSeg{s_beg, s_end, list_beg, list_end});
                }
            }
        }

        return table;
    }

    void upload_sweep_table(const SweepTable& table, IopGpuContext& ctx) {
        auto upload = [&]<typename T>(DeviceBuf<T>& dst, const std::vector<T>& src, const char* what) {
            if (src.empty()) return;
            dst.alloc(src.size(), what);
            ctx.upload_host_to_dev(dst.get(), src.data(), src.size() * sizeof(T), false);
        };
        num_segs = static_cast<uint32_t>(table.segs.size());
        upload(d_terms, table.terms, "malloc jag_red d_terms");
        upload(d_segs, table.segs, "malloc jag_red d_segs");
        upload(d_seg_terms, table.seg_terms, "malloc jag_red d_seg_terms");
    }

    GpuJaggedCompactInput compact_chunk(size_t off, size_t take, IopGpuContext& ctx) {
        const auto first = std::partition_point(compact_segments.begin(), compact_segments.end(), [&](const auto& seg) {
            return seg.offset + seg.count <= off;
        });
        const auto last = std::partition_point(first, compact_segments.end(), [&](const auto& seg) {
            return seg.offset < off + take;
        });
        if (first == last) return {nullptr, 0U};
        if (d_compact_stage.capacity() == 0) {
            return {d_source_segs.get() + (first - compact_segments.begin()), static_cast<uint32_t>(last - first)};
        }

        h_source_segs.clear();
        size_t stage_off = 0;
        for (const auto& seg : std::span(first, last)) {
            const size_t begin = std::max(off, seg.offset);
            const size_t end = std::min(off + take, seg.offset + seg.count);
            const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
            const size_t byte_off = (begin - seg.offset) * width;
            const uint8_t* bytes = nullptr;
            if (seg.device_bytes != nullptr) {
                bytes = static_cast<const uint8_t*>(seg.device_bytes) + byte_off;
            } else if (width != 0) {
                stage_off = (stage_off + 7ULL) & ~size_t(7ULL);
                const size_t byte_count = (end - begin) * width;
                ARCHZKP_CHECK(stage_off + byte_count <= d_compact_stage.capacity());
                bytes = d_compact_stage.get() + stage_off;
                ctx.upload_host_to_dev(d_compact_stage.get() + stage_off, seg.bytes.data() + byte_off,
                                       byte_count, false);
                stage_off += byte_count;
            }
            h_source_segs.push_back({begin, end, bytes, seg.codec});
        }
        ctx.upload_host_to_dev(d_source_segs.get(), h_source_segs.data(),
                               h_source_segs.size() * sizeof(GpuJaggedSourceSeg), false);
        return {d_source_segs.get(), static_cast<uint32_t>(h_source_segs.size())};
    }

    const Fp* prefetch_chunk_d_fp(size_t off,
                                  size_t take,
                                  bool is_first_pass,
                                  uint32_t slot,
                                  cudaStream_t target_stream,
                                  IopGpuContext& ctx) {
        if (off < resident_elems) {
            if (is_first_pass && !dense_fp_cached) {
                ctx.upload_host_to_dev_on_stream(d_dense_fp.get() + off, host_d_fp.data() + off,
                                                take * sizeof(Fp), target_stream, false);
            }
            return dense_fp_ptr + off;
        }
        ctx.upload_host_to_dev_on_stream(
            d_chunk_d[slot].get(), host_d_fp.data() + off, take * sizeof(Fp), target_stream, false);
        return d_chunk_d[slot].get();
    }

    template <typename LaunchFn>
    void for_each_chunk_pipelined(bool is_first_pass, bool reuse_staged_tail,
                                 IopGpuContext& ctx, LaunchFn&& launch_fn) {
        DualStreamGuard ds_guard{ctx};
        if (compact_source != nullptr) {
            std::optional<CompactFpRowSource::DeviceRead> read;
            if (std::any_of(compact_segments.begin(), compact_segments.end(), [](const auto& seg) {
                    return seg.device_bytes != nullptr;
                })) {
                read.emplace(compact_source->lock_device_segments_in_range(0, n_pack));
                read->mark_cuda_work();
            }
            for (size_t off = 0; off < n_pack; off += chunk_elems) {
                const size_t take = std::min(chunk_elems, n_pack - off);
                launch_fn(off, take, compact_chunk(off, take, ctx));
            }
            ds_guard.active = false;
            return;
        }
        if (compact_fp_ptr != nullptr) {
            for (size_t off = 0ULL; off < n_pack; off += chunk_elems) {
                const size_t take = std::min(chunk_elems, n_pack - off);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>(65535, (take + 255) / 256));
                const size_t stride = compact_mode == 3U ? sizeof(uint16_t) : sizeof(uint8_t);
                jagged_unpack_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    compact_fp_ptr + off * stride, compact_mode, take, d_chunk_d[0].get());
                check_cuda(cudaGetLastError(), "jag_red unpack fp");
                launch_fn(off, take, static_cast<const Fp*>(d_chunk_d[0].get()));
            }
            ds_guard.active = false;
            return;
        }

        const size_t num_chunks = (n_pack - 1) / chunk_elems + 1;
        const size_t resident_chunks = resident_elems == n_pack ? num_chunks : resident_elems / chunk_elems;
        size_t end = num_chunks;
        if (reuse_staged_tail && resident_chunks < num_chunks) {
            // These slots still hold the preceding polynomial's last source strips.
            end = num_chunks - std::min<size_t>(2, num_chunks - resident_chunks);
            for (size_t c = end; c < num_chunks; ++c) {
                const size_t off = c * chunk_elems;
                launch_fn(off, std::min(chunk_elems, n_pack - off), static_cast<const Fp*>(d_chunk_d[c & 1U].get()));
            }
        }

        const size_t direct_end = is_first_pass && !dense_fp_cached ? 0 : std::min(end, resident_chunks);
        auto launch_direct = [&] {
            for (size_t c = 0; c < direct_end; ++c) {
                const size_t off = c * chunk_elems;
                launch_fn(off, std::min(chunk_elems, n_pack - off), dense_fp_ptr + off);
            }
        };
        if (end - direct_end <= 1) {
            launch_direct();
            if (direct_end < end) {
                const size_t off = direct_end * chunk_elems;
                const size_t take = std::min(chunk_elems, n_pack - off);
                const auto* p = prefetch_chunk_d_fp(off, take, is_first_pass, direct_end & 1U, ctx.stream, ctx);
                launch_fn(off, take, p);
            }
            ds_guard.active = false;
            return;
        }

        check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "jag rec init comp0");
        check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "jag rec init comp1");
        const Fp* slot_ptr[2] = {};
        auto prefetch = [&](size_t c) {
            const uint32_t slot = static_cast<uint32_t>(c & 1U);
            const size_t off = c * chunk_elems;
            check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "jag wait comp");
            slot_ptr[slot] = prefetch_chunk_d_fp(off, std::min(chunk_elems, n_pack - off),
                                                is_first_pass, slot, ctx.copy_stream, ctx);
            check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "jag rec h2d");
        };
        prefetch(direct_end);
        launch_direct();
        for (size_t c = direct_end; c < end; ++c) {
            const uint32_t cur = static_cast<uint32_t>(c & 1U);
            const size_t off = c * chunk_elems;

            check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "jag wait h2d");
            launch_fn(off, std::min(chunk_elems, n_pack - off), slot_ptr[cur]);
            check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "jag rec comp");
            if (c + 1 < end) prefetch(c + 1);
        }
        ds_guard.active = false;
    }

    void maybe_enter_cpu_tail() {
        if (cpu_tail_active || cur_len > kCpuTailThresh) return;
        auto& ctx = iop_ctx();
        h_cur_d.resize(cur_len);
        h_cur_w.resize(cur_len);
        check_cuda(cudaMemcpyAsync(h_cur_d.data(), d_cur_d.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail d");
        check_cuda(cudaMemcpyAsync(h_cur_w.data(), d_cur_w.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail w");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag cpu_tail");
        d_cur_d.reset();
        d_cur_w.reset();
        d_nxt_d.reset();
        d_nxt_w.reset();
        d_cached_eval3.reset();
        cached_eval_round = UINT32_MAX;
        cached_eval_on_host = false;
        cpu_tail_active = true;
    }

    void fetch_acc3_from(const ExtField* dev_src, std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, dev_src, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag acc3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag acc3");
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }

    void fetch_acc3(std::array<ExtField, 3>& evals_out) {
        fetch_acc3_from(iop_ctx().d_acc3, evals_out);
    }
};

bool CudaJaggedReductionSession::can_fit_vram(size_t n_pack,
                                              uint32_t ell,
                                              size_t eq_slab_elems,
                                              const Fp* host_d_fp) noexcept {
    auto& ctx = iop_ctx();
    const bool cached_fp = ctx.lookup_cached_dev_ptr(host_d_fp, n_pack) != nullptr;
    const void* compact_ptr = nullptr;
    uint8_t compact_mode = 0;
    const bool cached_compact = !cached_fp && ctx.lookup_compact_dev_ptr(host_d_fp, n_pack, compact_ptr, compact_mode);
    return Impl::select_plan(n_pack, ell, eq_slab_elems * sizeof(ExtField),
                             cuda_query_free_vram_bytes_with_reclaim(ctx.idle_device_scratch_bytes()),
                             cached_fp, cached_compact).valid;
}

CudaJaggedReductionSession::CudaJaggedReductionSession(std::span<const Fp> d_dense_fp,
                                                       uint32_t ell,
                                                       const GpuJaggedWeightPlan& plan,
                                                       uint32_t forced_stream_rounds,
                                                       bool force_stream_d_fp)
    : CudaJaggedReductionSession(d_dense_fp, ell, plan, forced_stream_rounds, force_stream_d_fp, false) {}

std::unique_ptr<CudaJaggedReductionSession> CudaJaggedReductionSession::try_create(
    std::span<const Fp> d_dense_fp, uint32_t ell, const GpuJaggedWeightPlan& plan) {
    auto session = std::unique_ptr<CudaJaggedReductionSession>(
        new CudaJaggedReductionSession(d_dense_fp, ell, plan, 0U, false, true));
    if (!session->impl_) session.reset();
    return session;
}

CudaJaggedReductionSession::CudaJaggedReductionSession(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

std::unique_ptr<CudaJaggedReductionSession> CudaJaggedReductionSession::try_create(
    const CompactFpRowSource& source, size_t n_pack, uint32_t ell, const GpuJaggedWeightPlan& plan) {
    return try_create(source, n_pack, ell, plan, 0U);
}

std::unique_ptr<CudaJaggedReductionSession> CudaJaggedReductionSession::try_create(
    const CompactFpRowSource& source, size_t n_pack, uint32_t ell, const GpuJaggedWeightPlan& plan,
    uint32_t forced_stream_rounds) {
    if (n_pack == 0 || ell == 0 || ell >= sizeof(size_t) * 8 || n_pack > (size_t(1) << ell) ||
        n_pack > source.m_rows() * source.k_data()) return nullptr;
    auto impl = std::make_unique<Impl>();
    impl->n_pack = n_pack;
    impl->ell = ell;
    const auto sweep = impl->build_sweep_table(plan);
    {
        const auto read = source.lock_device_segments_in_range(0, n_pack);
        const auto segments = read.segments();
        if (segments.size() > UINT32_MAX) return nullptr;
        impl->compact_segments.assign(segments.begin(), segments.end());
    }
    const auto& segments = impl->compact_segments;
    const uint64_t metadata_bytes = sweep.size_bytes() + plan.eq_slab.size() * sizeof(ExtField) +
        segments.size() * sizeof(GpuJaggedSourceSeg);
    Impl::CompactStaging staging;
    for (const auto& seg : segments) {
        const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
        if (seg.device_bytes == nullptr && width != 0) {
            staging.host_bytes += std::min({seg.count, n_pack - seg.offset, Impl::kChunkElems}) * width;
            staging.max_width = std::max(staging.max_width, width);
            ++staging.num_host_segments;
        }
    }

    auto& ctx = iop_ctx();
    if (ctx.idle_device_scratch_bytes() != 0) ctx.release_device_scratch();
    const auto exec = Impl::select_plan(n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes(),
                                        false, false, forced_stream_rounds, false, &staging);
    if (!exec.valid) return nullptr;

    ctx.ensure_init();
    impl->compact_source = &source;
    impl->stream_rounds = exec.stream_rounds;
    impl->chunk_elems = exec.chunk_elems;
    impl->resident_elems = exec.resident_elems;
    impl->next_elems = exec.next_elems;
    DualStreamGuard guard{ctx};
    if (!plan.eq_slab.empty()) {
        impl->d_eq_slab.alloc(plan.eq_slab.size(), "compact Jagged weights");
        ctx.upload_host_to_dev(impl->d_eq_slab.get(), plan.eq_slab.data(),
                               plan.eq_slab.size() * sizeof(ExtField), false);
    }
    impl->upload_sweep_table(sweep, ctx);
    impl->d_source_segs.alloc(segments.size(), "compact Jagged segment descriptors");
    impl->d_compact_stage.alloc(staging.bytes_for(exec.chunk_elems), "compact Jagged host staging");
    impl->h_source_segs.reserve(segments.size());
    if (staging.num_host_segments == 0) {
        for (const auto& seg : segments) {
            impl->h_source_segs.push_back({seg.offset, seg.offset + seg.count,
                                          static_cast<const uint8_t*>(seg.device_bytes), seg.codec});
        }
        ctx.upload_host_to_dev(impl->d_source_segs.get(), impl->h_source_segs.data(),
                               segments.size() * sizeof(GpuJaggedSourceSeg), false);
    }
    guard.active = false;
    return std::unique_ptr<CudaJaggedReductionSession>(new CudaJaggedReductionSession(std::move(impl)));
}

CudaJaggedReductionSession::CudaJaggedReductionSession(std::span<const Fp> d_dense_fp,
                                                       uint32_t ell,
                                                       const GpuJaggedWeightPlan& plan,
                                                       uint32_t forced_stream_rounds,
                                                       bool force_stream_d_fp,
                                                       bool allow_no_plan)
    : impl_(std::make_unique<Impl>()) {
    ARCHZKP_CHECK(!d_dense_fp.empty() && ell >= 1U);
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    impl_->host_d_fp = d_dense_fp;
    impl_->n_pack = d_dense_fp.size();
    impl_->ell = ell;

    const Fp* cached_d = force_stream_d_fp ? nullptr : ctx.lookup_cached_dev_ptr(d_dense_fp.data(), d_dense_fp.size());
    const void* compact_ptr = nullptr;
    uint8_t compact_mode = 0;
    const bool cached_compact = !force_stream_d_fp && !cached_d &&
        ctx.lookup_compact_dev_ptr(d_dense_fp.data(), d_dense_fp.size(), compact_ptr, compact_mode);
    const auto sweep_table = impl_->build_sweep_table(plan);
    const uint64_t metadata_bytes = sweep_table.size_bytes() + plan.eq_slab.size() * sizeof(ExtField);
    if (ctx.idle_device_scratch_bytes() != 0) ctx.release_device_scratch();
    const auto exec = Impl::select_plan(impl_->n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes(),
                                        cached_d != nullptr, cached_compact, forced_stream_rounds, force_stream_d_fp);
    if (!exec.valid) {
        ARCHZKP_CHECK(allow_no_plan);
        impl_.reset();
        return;
    }

    impl_->stream_rounds = exec.stream_rounds;
    impl_->chunk_elems = exec.chunk_elems;
    impl_->resident_elems = exec.resident_elems;
    impl_->next_elems = exec.next_elems;
    impl_->dense_fp_cached = (cached_d != nullptr);
    impl_->dense_fp_ptr = cached_d;
    impl_->compact_fp_ptr = static_cast<const uint8_t*>(compact_ptr);
    impl_->compact_mode = compact_mode;

    DualStreamGuard guard{ctx};
    if (!plan.eq_slab.empty()) {
        impl_->d_eq_slab.alloc(plan.eq_slab.size(), "malloc jag_red d_eq_slab");
        ctx.upload_host_to_dev(impl_->d_eq_slab.get(), plan.eq_slab.data(),
                               plan.eq_slab.size() * sizeof(ExtField), false);
    }
    impl_->upload_sweep_table(sweep_table, ctx);

    if (cached_compact) {
        impl_->d_chunk_d[0].alloc(exec.chunk_elems, "malloc jag_red unpacked fp");
    } else if (!cached_d) {
        if (exec.resident_elems > 0) {
            impl_->d_dense_fp.alloc(exec.resident_elems, "malloc jag_red d_dense_fp");
            impl_->dense_fp_ptr = impl_->d_dense_fp.get();
        }
        const auto slots = Impl::staging_elems(impl_->n_pack, exec.chunk_elems, exec.resident_elems);
        impl_->d_chunk_d[0].alloc(slots[0], "malloc jag_red d_chunk_d0");
        impl_->d_chunk_d[1].alloc(slots[1], "malloc jag_red d_chunk_d1");
    }
    guard.active = false;
}

CudaJaggedReductionSession::~CudaJaggedReductionSession() = default;

uint32_t CudaJaggedReductionSession::stream_rounds() const noexcept {
    return impl_->stream_rounds;
}

void CudaJaggedReductionSession::eval_round(uint32_t r, std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cached_eval_round == r) {
        impl_->cached_eval_round = UINT32_MAX;
        if (impl_->cached_eval_on_host) {
            impl_->cached_eval_on_host = false;
            evals_out = impl_->cached_eval_host;
        } else {
            impl_->fetch_acc3_from(impl_->d_cached_eval3.get(), evals_out);
        }
        return;
    }

    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        ExtField f0 = ExtField::zero();
        ExtField f1 = ExtField::zero();
        ExtField f2 = ExtField::zero();
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField d2 = (d1 + d1) - d0;
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            const ExtField w2 = (w1 + w1) - w0;
            f0 += d0 * w0;
            f1 += d1 * w1;
            f2 += d2 * w2;
        }
        evals_out = {f0, f1, f2};
        return;
    }

    auto& ctx = iop_ctx();

    if (r < impl_->stream_rounds) {
        check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset jag_red acc3");

        if (r >= 1U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), r));
        }

        const size_t pair_mask = (size_t(1) << (r + 1U)) - 1ULL;
        impl_->for_each_chunk_pipelined(r == 0U, false, ctx, [&](size_t off, size_t take, auto input) {
            if (r == 0U) {
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                jagged_sc_eval_fp_inline_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    input, static_cast<uint64_t>(off), take, pairs,
                    impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                    impl_->d_eq_slab.get(), ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval0 inline");
            } else {
                const size_t pairs = (take + pair_mask) >> (r + 1U);
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                const size_t smem = (1ULL << r) * sizeof(ExtField);
                jagged_sc_eval_folded_r_inline_kernel<<<blocks, 256, smem, ctx.stream>>>(
                    input, static_cast<uint64_t>(off), take, pairs, r, ctx.d_fold_w,
                    impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                    impl_->d_eq_slab.get(), ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval_folded_r inline");
            }
        });
        impl_->fetch_acc3(evals_out);
        impl_->staged_tail_ready = r + 1U == impl_->stream_rounds;
        return;
    }

    // Resident HBM3 round r >= stream_rounds (fallback if not already fused into previous fold_round)
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, ctx.d_bout);
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_red resident eval");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red resident out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red resident eval");
    evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
}

void CudaJaggedReductionSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        impl_->h_nxt_d.resize(pairs);
        impl_->h_nxt_w.resize(pairs);
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            impl_->h_nxt_d[i] = d0 + gamma_r * (d1 - d0);
            impl_->h_nxt_w[i] = w0 + gamma_r * (w1 - w0);
        }
        impl_->h_cur_d.swap(impl_->h_nxt_d);
        impl_->h_cur_w.swap(impl_->h_nxt_w);
        impl_->cur_len = pairs;
        return;
    }

    auto& ctx = iop_ctx();

    if (r < impl_->stream_rounds) {
        impl_->saved_gammas[r] = gamma_r;
        if (r + 1U < impl_->stream_rounds) {
            return;
        }

        const uint32_t rs = impl_->stream_rounds;
        const size_t rs_mask = (size_t(1) << rs) - 1ULL;
        const size_t n_res = (impl_->n_pack + rs_mask) >> rs;
        impl_->d_cur_d.alloc(n_res, "malloc jag_red d_cur_d");
        impl_->d_cur_w.alloc(n_res, "malloc jag_red d_cur_w");

        const bool fuse_next_eval = (r + 1U < impl_->ell) && (n_res > Impl::kCpuTailThresh);
        if (fuse_next_eval) {
            check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset jag_red fold acc3");
        }

        auto launch_stream_fold_chunk = [&](size_t off, size_t take, auto input) {
            const size_t out_off = off >> rs;
            ARCHZKP_CHECK((out_off & 1ULL) == 0ULL);
            const size_t out_count = (take + rs_mask) >> rs;
            const size_t work = (out_count + 1ULL) >> 1;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(fuse_next_eval ? IopGpuContext::kMaxReduceBlocks : 65535ULL,
                                 (work + 255ULL) / 256ULL));

            if (rs == 1U) {
                if (fuse_next_eval) {
                    jagged_sc_fold1_eval_inline_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
                        input, static_cast<uint64_t>(off), take, out_count, gamma_r,
                        impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                        impl_->d_eq_slab.get(), impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off,
                        ctx.d_bout);
                    jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                    check_cuda(cudaGetLastError(), "jag_red stream fold1_eval inline");
                } else {
                    const unsigned fold_blocks = static_cast<unsigned>((out_count + 255ULL) / 256ULL);
                    jagged_sc_fold1_eval_inline_kernel<false><<<fold_blocks, 256, 0, ctx.stream>>>(
                        input, static_cast<uint64_t>(off), take, out_count, gamma_r,
                        impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                        impl_->d_eq_slab.get(), impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off,
                        nullptr);
                    check_cuda(cudaGetLastError(), "jag_red stream fold1 inline");
                }
            } else {
                const size_t smem = (1ULL << rs) * sizeof(ExtField);
                if (fuse_next_eval) {
                    jagged_sc_fold_r_eval_inline_kernel<true><<<blocks, 256, smem, ctx.stream>>>(
                        input, static_cast<uint64_t>(off), take, out_count, rs, ctx.d_fold_w,
                        impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                        impl_->d_eq_slab.get(), impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off,
                        ctx.d_bout);
                    jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                    check_cuda(cudaGetLastError(), "jag_red stream fold_r_eval inline");
                } else {
                    jagged_sc_fold_r_eval_inline_kernel<false><<<blocks, 256, smem, ctx.stream>>>(
                        input, static_cast<uint64_t>(off), take, out_count, rs, ctx.d_fold_w,
                        impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                        impl_->d_eq_slab.get(), impl_->d_cur_d.get() + out_off, impl_->d_cur_w.get() + out_off,
                        nullptr);
                    check_cuda(cudaGetLastError(), "jag_red stream fold_r inline");
                }
            }
        };

        if (rs >= 2U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), rs));
        }
        // Materialize both tables and evaluate round rs using the same reads.
        impl_->for_each_chunk_pipelined(false, impl_->staged_tail_ready, ctx, launch_stream_fold_chunk);

        if (fuse_next_eval) {
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "d2h jag_red fused fold acc3");
        }
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red stream fold");
        if (fuse_next_eval) {
            impl_->cached_eval_host = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            impl_->cached_eval_round = r + 1U;
            impl_->cached_eval_on_host = true;
        }

        impl_->d_dense_fp.reset();
        impl_->d_chunk_d[0].reset();
        impl_->d_chunk_d[1].reset();
        impl_->d_source_segs.reset();
        impl_->d_compact_stage.reset();
        impl_->compact_segments.clear();
        impl_->compact_source = nullptr;
        impl_->d_eq_slab.reset();
        impl_->d_segs.reset();
        impl_->d_seg_terms.reset();
        impl_->d_terms.reset();
        impl_->num_segs = 0U;
        impl_->cur_len = n_res;
        impl_->maybe_enter_cpu_tail();
        impl_->d_nxt_d.alloc(impl_->next_elems, "malloc jag_red d_nxt_d");
        impl_->d_nxt_w.alloc(impl_->next_elems, "malloc jag_red d_nxt_w");
        return;
    }

    // Resident HBM3 fold (fusing next-round evaluation when staying on GPU!)
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const bool fuse_next_eval = (r + 1U < impl_->ell) && (pairs > Impl::kCpuTailThresh);
    const size_t prefix = std::min(pairs, impl_->d_nxt_d.capacity());
    const bool in_place = prefix < pairs;
    if (fuse_next_eval) {
        impl_->d_cached_eval3.ensure(3ULL, "malloc jag_red d_cached_eval3");
        if (in_place) {
            check_cuda(cudaMemsetAsync(impl_->d_cached_eval3.get(), 0, 3 * sizeof(ExtField), ctx.stream),
                       "memset jag_red sliced fold acc3");
        }
        impl_->cached_eval_round = r + 1U;
        impl_->cached_eval_on_host = false;
    }

    auto launch_fold = [&](size_t off, size_t count, ExtField* d_out, ExtField* w_out) {
        const size_t input = 2 * off;
        const size_t len = std::min(2 * count, impl_->cur_len - input);
        const ExtField* d = impl_->d_cur_d.get() + input;
        const ExtField* w = impl_->d_cur_w.get() + input;
        if (fuse_next_eval) {
            const size_t nxt_pairs = (count + 1) / 2;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (nxt_pairs + 255) / 256));
            jagged_sc_fold_eval_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                d, w, len, count, gamma_r, d_out, w_out, ctx.d_bout);
            if (in_place) {
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(
                    ctx.d_bout, blocks, impl_->d_cached_eval3.get());
            } else {
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(
                    ctx.d_bout, blocks, impl_->d_cached_eval3.get());
            }
            check_cuda(cudaGetLastError(), "jag_red resident fold_eval");
        } else {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((count + 255) / 256, 65535));
            jagged_sc_fold_ext_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(d, w, len, count, gamma_r, d_out, w_out);
            check_cuda(cudaGetLastError(), "jag_red resident fold");
        }
    };
    launch_fold(0, prefix, impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    if (in_place) {
        // Output [off, off + count) is below its input [2*off, 2*(off + count)).
        // The scratch prefix is even, so only the final slice can end on a partial evaluation pair.
        for (size_t off = prefix; off < pairs;) {
            const size_t count = std::min(off, pairs - off);
            launch_fold(off, count, impl_->d_cur_d.get() + off, impl_->d_cur_w.get() + off);
            off += count;
        }
        check_cuda(cudaMemcpyAsync(impl_->d_cur_d.get(), impl_->d_nxt_d.get(), prefix * sizeof(ExtField),
                                   cudaMemcpyDeviceToDevice, ctx.stream), "jag_red copy folded d prefix");
        check_cuda(cudaMemcpyAsync(impl_->d_cur_w.get(), impl_->d_nxt_w.get(), prefix * sizeof(ExtField),
                                   cudaMemcpyDeviceToDevice, ctx.stream), "jag_red copy folded w prefix");
    } else {
        std::swap(impl_->d_cur_d, impl_->d_nxt_d);
        std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    }
    impl_->cur_len = pairs;
    impl_->maybe_enter_cpu_tail();
}

std::pair<ExtField, ExtField> CudaJaggedReductionSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    if (impl_->cpu_tail_active) {
        ARCHZKP_CHECK(impl_->h_cur_d.size() == 1ULL && impl_->h_cur_w.size() == 1ULL);
        return {impl_->h_cur_d[0], impl_->h_cur_w[0]};
    }
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->d_cur_d.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red d_end");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_w.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red w_end");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

}  // namespace archzkp::cuda
