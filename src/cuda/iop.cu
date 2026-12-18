#include "archzkp/iop/iop.hpp"
#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace archzkp::cuda {

// Cross-arena idle VRAM reclaim helper implemented in src/cuda/pools_stream.cu.
void cuda_pools_release_device_scratch() noexcept;

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255ULL);
}

inline bool iop_profile_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("ARCHZKP_PROFILE");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

inline double iop_now_ms() noexcept {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

struct EqHiTaskGrid {
    size_t n_lo = 1ULL;
    size_t n_hi = 1ULL;
    size_t chunk_len = 1ULL;
    uint32_t log2_chunks = 0U;
    uint32_t log2_n_lo = 0U;
    size_t num_tasks = 1ULL;
    unsigned num_blocks = 1U;
};

inline EqHiTaskGrid make_eq_hi_task_grid(size_t n_lo,
                                         size_t n_hi,
                                         uint32_t log2_n_lo,
                                         unsigned max_blocks,
                                         size_t min_chunk = 512ULL) noexcept {
    EqHiTaskGrid g{};
    g.n_lo = n_lo;
    g.n_hi = n_hi;
    g.log2_n_lo = log2_n_lo;
    uint32_t lc = 0U;
    while ((n_hi << lc) < 512ULL && (n_lo >> (lc + 1U)) >= min_chunk) {
        ++lc;
    }
    g.log2_chunks = lc;
    g.chunk_len = n_lo >> lc;
    g.num_tasks = n_hi << lc;
    g.num_blocks = static_cast<unsigned>(std::min<size_t>(max_blocks, std::max<size_t>(1ULL, g.num_tasks)));
    return g;
}

// Exact evaluation of degree-2 univariate polynomial f(X) passing through (0,e0), (1,e1), (2,e2) at gamma.
inline ExtField eval_quad_at_gamma(const std::array<ExtField, 3>& e, ExtField gamma) noexcept {
    static const Fp kInv2 = Fp::from_raw_unchecked((GOLDILOCKS_P + 1ULL) >> 1U);
    const ExtField c2 = (e[2] - (e[1] + e[1]) + e[0]) * kInv2;
    const ExtField c1 = (e[1] - e[0]) - c2;
    return e[0] + gamma * (c1 + gamma * c2);
}

// Exact evaluation of degree-d (d in {1,2,3}) univariate polynomial passing through (0..d, e[0..d]) at gamma.
inline ExtField eval_poly_deg_at_gamma(uint32_t deg, const std::array<ExtField, 4>& e, ExtField gamma) noexcept {
    if (deg == 1U) {
        return e[0] + gamma * (e[1] - e[0]);
    }
    if (deg == 2U) {
        return eval_quad_at_gamma({e[0], e[1], e[2]}, gamma);
    }
    // deg == 3: Newton forward differences at 0, 1, 2, 3
    static const Fp kInv2 = Fp::from_raw_unchecked((GOLDILOCKS_P + 1ULL) >> 1U);
    static const Fp kInv6 = Fp::from_raw_unchecked(6ULL).inv();
    const ExtField d1_0 = e[1] - e[0];
    const ExtField d1_1 = e[2] - e[1];
    const ExtField d1_2 = e[3] - e[2];
    const ExtField d2_0 = d1_1 - d1_0;
    const ExtField d2_1 = d1_2 - d1_1;
    const ExtField d3_0 = d2_1 - d2_0;
    const ExtField g1 = gamma - ExtField::one();
    const ExtField g2 = g1 - ExtField::one();
    return e[0] + gamma * (d1_0 + g1 * (d2_0 * kInv2 + g2 * (d3_0 * kInv6)));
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

cudaError_t iop_try_cuda_malloc(void** ptr, size_t bytes, bool allow_iop_scratch_reclaim = true) noexcept;

template <typename T>
inline cudaError_t iop_try_cuda_malloc_typed(T** ptr,
                                             size_t bytes,
                                             bool allow_iop_scratch_reclaim = true) noexcept {
    void* raw = nullptr;
    const cudaError_t err = iop_try_cuda_malloc(&raw, bytes, allow_iop_scratch_reclaim);
    *ptr = static_cast<T*>(raw);
    return err;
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
            check_cuda(iop_try_cuda_malloc_typed(&ptr, count * sizeof(T)), what);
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
    static constexpr uint32_t kMetaStageSlots = 16U;             // 16-slot ring (eliminates Jagged intra-chunk sync stalls!)
    static constexpr size_t kMetaStageBytes = 256ULL << 10;      // 256 KiB x 16 = 4 MiB total pinned metadata staging
    static constexpr size_t kMaxRetainedArenaBytes = 20ULL << 30;  // Keep up to 20 GiB across IOP calls (freed pre-PCS)
    static constexpr size_t kArenaGranularity = 64ULL << 20;
    static constexpr unsigned kMaxReduceBlocks = 1056U;          // 8 * 132 SMs on Hopper H200

    bool initialized = false;
    bool imma_supported = false;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev_meta_stage[kMetaStageSlots] = {};
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
    uint8_t* h_stage[2] = {nullptr, nullptr};
    uint8_t* h_meta_stage_slab = nullptr;
    bool stage_pending[2] = {false, false};
    bool meta_stage_pending[kMetaStageSlots] = {};
    cudaStream_t stage_stream[2] = {nullptr, nullptr};
    uint32_t next_stage_slot = 0U;
    uint32_t next_meta_slot = 0U;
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
    uint32_t aux_in_use_depth = 0U;
    uint32_t tau_in_use_depth = 0U;
    static constexpr size_t kCompactPadElems = 1ULL << 20;
    DeviceBuf<Fp> compact_pad[2];
    uint32_t compact_pad_in_use_depth[2] = {0U, 0U};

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
        for (uint32_t i = 0U; i < kMetaStageSlots; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_meta_stage[i], cudaEventDisableTiming), "iop create meta event");
        }
        check_cuda(cudaMallocHost(&h_scalar_out, 16ULL * sizeof(ExtField)), "iop mallocHost h_scalar_out");
        check_cuda(cudaMallocHost(&h_pole_out, sizeof(uint32_t)), "iop mallocHost h_pole_out");
        check_cuda(iop_try_cuda_malloc_typed(&d_out4, 4ULL * sizeof(ExtField), false), "iop malloc d_out4");
        check_cuda(iop_try_cuda_malloc_typed(&d_acc3, 3ULL * sizeof(ExtField), false), "iop malloc d_acc3");
        check_cuda(iop_try_cuda_malloc_typed(&d_acc4, 4ULL * sizeof(ExtField), false), "iop malloc d_acc4");
        check_cuda(iop_try_cuda_malloc_typed(&d_pole, sizeof(uint32_t), false), "iop malloc d_pole");
        cap_bout = 4ULL * kMaxReduceBlocks;
        check_cuda(iop_try_cuda_malloc_typed(&d_bout, cap_bout * sizeof(ExtField), false), "iop malloc d_bout");
        cap_tau = 64ULL;
        check_cuda(iop_try_cuda_malloc_typed(&d_tau, cap_tau * sizeof(ExtField), false), "iop malloc d_tau");
        check_cuda(
            iop_try_cuda_malloc_typed(&d_fold_w,
                                      (1ULL << CudaJaggedReductionSession::kMaxStreamRounds) * sizeof(ExtField), false),
            "iop malloc d_fold_w");
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            imma_supported = (cc_major >= 8);
        } else {
            (void)cudaGetLastError();
            imma_supported = false;
        }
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
        if (n_lo > cap_eq_lo || (n_lo > 0ULL && d_eq_lo == nullptr)) {
            if (d_eq_lo != nullptr) {
                sync_streams_noexcept();
                (void)cudaFree(d_eq_lo);
                d_eq_lo = nullptr;
                cap_eq_lo = 0;
            }
            const size_t alloc_n = std::max<size_t>(n_lo, 1ULL << 16);
            check_cuda(iop_try_cuda_malloc_typed(&d_eq_lo, alloc_n * sizeof(ExtField), false), "iop malloc d_eq_lo");
            cap_eq_lo = alloc_n;
        }
        if (n_hi > cap_eq_hi || (n_hi > 0ULL && d_eq_hi == nullptr)) {
            if (d_eq_hi != nullptr) {
                sync_streams_noexcept();
                (void)cudaFree(d_eq_hi);
                d_eq_hi = nullptr;
                cap_eq_hi = 0;
            }
            const size_t alloc_n = std::max<size_t>(n_hi, 1ULL << 16);
            check_cuda(iop_try_cuda_malloc_typed(&d_eq_hi, alloc_n * sizeof(ExtField), false), "iop malloc d_eq_hi");
            cap_eq_hi = alloc_n;
        }
    }

    void ensure_tau_cap(size_t n) {
        ensure_init();
        if (n > cap_tau || (n > 0ULL && d_tau == nullptr)) {
            if (d_tau != nullptr) {
                sync_streams_noexcept();
                (void)cudaFree(d_tau);
                d_tau = nullptr;
                cap_tau = 0;
            }
            const size_t alloc_n = std::max<size_t>(n, 64ULL);
            check_cuda(iop_try_cuda_malloc_typed(&d_tau, alloc_n * sizeof(ExtField), false), "iop malloc d_tau");
            cap_tau = alloc_n;
        }
    }

    void ensure_meta_staging() {
        ensure_init();
        if (h_meta_stage_slab == nullptr) {
            check_cuda(cudaMallocHost(&h_meta_stage_slab, static_cast<size_t>(kMetaStageSlots) * kMetaStageBytes),
                       "iop mallocHost meta_stage_slab");
        }
    }

    void clear_stage_pending_for_stream(cudaStream_t synced_stream) noexcept {
        for (int s = 0; s < 2; ++s) {
            if (stage_pending[s] && stage_stream[s] == synced_stream) {
                stage_pending[s] = false;
                stage_stream[s] = nullptr;
            }
        }
        if (synced_stream == stream) {
            for (uint32_t s = 0U; s < kMetaStageSlots; ++s) {
                meta_stage_pending[s] = false;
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

    // Non-blocking compute-stream descriptor upload using dedicated pinned metadata staging so
    // bulk H2D transfers on copy_stream never stall waiting on compute-stream kernels.
    void upload_meta_to_dev(void* dst_dev, const void* src_host, size_t bytes) {
        if (bytes == 0ULL) return;
        if (bytes > kMetaStageBytes) {
            upload_host_to_dev(dst_dev, src_host, bytes, false);
            return;
        }
        ensure_meta_staging();
        const uint32_t slot = next_meta_slot;
        next_meta_slot = (slot + 1U) & (kMetaStageSlots - 1U);
        if (meta_stage_pending[slot]) {
            check_cuda(cudaEventSynchronize(ev_meta_stage[slot]), "iop upload meta sync");
            meta_stage_pending[slot] = false;
        }
        uint8_t* const host_slot = h_meta_stage_slab + static_cast<size_t>(slot) * kMetaStageBytes;
        std::memcpy(host_slot, src_host, bytes);
        check_cuda(cudaMemcpyAsync(dst_dev, host_slot, bytes, cudaMemcpyHostToDevice, stream),
                   "iop upload meta h2d");
        check_cuda(cudaEventRecord(ev_meta_stage[slot], stream), "iop upload meta event");
        meta_stage_pending[slot] = true;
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
                cudaError_t err = iop_try_cuda_malloc_typed(&d_arena, alloc_bytes);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    alloc_bytes = aligned_need;
                    check_cuda(iop_try_cuda_malloc_typed(&d_arena, alloc_bytes), "iop malloc d_arena");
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
            if (iop_try_cuda_malloc(&d_ptr, alloc_b) != cudaSuccess) {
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

    void release_idle_arena() noexcept {
        if (!initialized || arena_in_use || d_arena == nullptr) return;
        sync_streams_noexcept();
        (void)cudaFree(d_arena);
        d_arena = nullptr;
        arena_cap = 0;
    }

    // Reclaim idle GPU VRAM scratch (d_arena / compact_pad / d_eq_lo / d_eq_hi / d_tau)
    // WITHOUT churning pinned host staging!
    void release_device_scratch() noexcept {
        if (!initialized) return;
        sync_streams_noexcept();
        if (!arena_in_use && d_arena != nullptr) {
            (void)cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
        for (size_t slot = 0; slot < 2; ++slot) {
            if (compact_pad_in_use_depth[slot] == 0U) {
                compact_pad[slot].reset();
            }
        }
        if (aux_in_use_depth == 0U) {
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
            if (tau_in_use_depth == 0U && d_tau != nullptr) {
                (void)cudaFree(d_tau);
                d_tau = nullptr;
                cap_tau = 0;
            }
        }
    }

    size_t idle_device_scratch_bytes() const noexcept {
        const size_t arena = arena_in_use ? 0 : arena_cap;
        const size_t eq = (aux_in_use_depth > 0U) ? 0 : (cap_eq_lo + cap_eq_hi) * sizeof(ExtField);
        const size_t tau = (aux_in_use_depth > 0U || tau_in_use_depth > 0U) ? 0 : cap_tau * sizeof(ExtField);
        const size_t pad0 = (compact_pad_in_use_depth[0] > 0U) ? 0 : compact_pad[0].capacity() * sizeof(Fp);
        const size_t pad1 = (compact_pad_in_use_depth[1] > 0U) ? 0 : compact_pad[1].capacity() * sizeof(Fp);
        return arena + eq + tau + pad0 + pad1;
    }

    void sync_streams_noexcept() noexcept {
        if (!initialized) return;
        if (copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
            clear_stage_pending_for_stream(copy_stream);
        }
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            clear_stage_pending_for_stream(stream);
        }
        (void)cudaStreamSynchronize(nullptr);
    }

    void release_scratch() noexcept {
        if (!initialized) return;
        release_device_scratch();
        stage_pending[0] = false;
        stage_pending[1] = false;
        for (uint32_t s = 0U; s < kMetaStageSlots; ++s) {
            meta_stage_pending[s] = false;
        }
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
        if (h_meta_stage_slab != nullptr) {
            (void)cudaFreeHost(h_meta_stage_slab);
            h_meta_stage_slab = nullptr;
        }
    }
};

template <typename KernelPtr>
inline void set_iop_smem_carveout_once(std::atomic<bool>& done, KernelPtr kernel, int pct) noexcept {
    if (!done.exchange(true, std::memory_order_relaxed)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, pct) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
}

std::atomic<int> g_iop_arena_mode{-1};  // -1: follow env ARCHZKP_GPU_ARENA, 0: off, 1: on

bool iop_arena_enabled_flag() noexcept {
    int mode = g_iop_arena_mode.load(std::memory_order_acquire);
    if (mode < 0) {
        const char* env = std::getenv("ARCHZKP_GPU_ARENA");
        const bool env_on = (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0 &&
                             std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0);
        const int resolved = env_on ? 1 : 0;
        int expected = -1;
        (void)g_iop_arena_mode.compare_exchange_strong(expected, resolved, std::memory_order_acq_rel);
        mode = g_iop_arena_mode.load(std::memory_order_acquire);
    }
    return mode == 1;
}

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

struct ScopedAuxInUseGuard {
    IopGpuContext* ctx = nullptr;
    explicit ScopedAuxInUseGuard(IopGpuContext& c, bool enable = true) noexcept
        : ctx(enable ? &c : nullptr) {
        if (ctx != nullptr) ++ctx->aux_in_use_depth;
    }
    ScopedAuxInUseGuard(const ScopedAuxInUseGuard&) = delete;
    ScopedAuxInUseGuard& operator=(const ScopedAuxInUseGuard&) = delete;
    ~ScopedAuxInUseGuard() noexcept {
        if (ctx != nullptr) --ctx->aux_in_use_depth;
    }
};

struct ScopedTauInUseGuard {
    IopGpuContext* ctx = nullptr;
    ScopedTauInUseGuard() = default;
    explicit ScopedTauInUseGuard(IopGpuContext& c) noexcept : ctx(&c) {
        ++ctx->tau_in_use_depth;
    }
    ScopedTauInUseGuard(const ScopedTauInUseGuard&) = delete;
    ScopedTauInUseGuard& operator=(const ScopedTauInUseGuard&) = delete;
    ScopedTauInUseGuard(ScopedTauInUseGuard&& o) noexcept : ctx(o.ctx) {
        o.ctx = nullptr;
    }
    ScopedTauInUseGuard& operator=(ScopedTauInUseGuard&& o) noexcept {
        if (this != &o) {
            reset();
            ctx = o.ctx;
            o.ctx = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (ctx != nullptr) {
            --ctx->tau_in_use_depth;
            ctx = nullptr;
        }
    }
    ~ScopedTauInUseGuard() noexcept { reset(); }
};

struct ScopedCompactPadGuard {
    IopGpuContext& ctx;
    size_t slot;
    ScopedCompactPadGuard(IopGpuContext& c, size_t s) noexcept : ctx(c), slot(s) {
        ++ctx.compact_pad_in_use_depth[slot];
    }
    ScopedCompactPadGuard(const ScopedCompactPadGuard&) = delete;
    ScopedCompactPadGuard& operator=(const ScopedCompactPadGuard&) = delete;
    ~ScopedCompactPadGuard() noexcept {
        --ctx.compact_pad_in_use_depth[slot];
    }
};

// Intentionally leaked singleton pointer: avoids CUDA driver calls during static exit destruction.
IopGpuContext& iop_ctx() {
    static IopGpuContext* g_ctx = new IopGpuContext();
    return *g_ctx;
}

cudaError_t iop_try_cuda_malloc(void** ptr, size_t bytes, bool allow_iop_scratch_reclaim) noexcept {
    *ptr = nullptr;
    if (bytes == 0ULL) return cudaSuccess;
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        cuda_release_idle_compact_decode_scratch();
        release_gpu_arena();
        cuda_pools_release_device_scratch();
        auto& ctx = iop_ctx();
        if (ctx.initialized) {
            if (allow_iop_scratch_reclaim) {
                ctx.release_device_scratch();
            } else if (!ctx.arena_in_use && ctx.d_arena != nullptr) {
                ctx.sync_streams_noexcept();
                (void)cudaFree(ctx.d_arena);
                ctx.d_arena = nullptr;
                ctx.arena_cap = 0;
            }
        }
        err = cudaMalloc(ptr, bytes);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return err;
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

__device__ __forceinline__ Fp dev_warp_reduce_fp(Fp v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t r = __shfl_down_sync(0xFFFFFFFFU, v.v, offset);
        v += Fp::from_raw_unchecked(r);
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

__device__ __forceinline__ ExtField dev_load_smem_ext_slot(const uint64_t* s_buf,
                                                           uint32_t k,
                                                           unsigned tid) {
    const uint32_t base = (k * 3U) << 8U;
    return ExtField(Fp::from_raw_unchecked(s_buf[base + (0U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_buf[base + (1U << 8U) + tid]),
                    Fp::from_raw_unchecked(s_buf[base + (2U << 8U) + tid]));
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

__device__ __forceinline__ void dev_accum_smem_fp_slot(uint64_t* s_acc,
                                                       uint32_t k,
                                                       unsigned tid,
                                                       Fp delta) {
    const uint32_t off = (k << 8U) + tid;
    const Fp c0 = Fp::from_raw_unchecked(s_acc[off]) + delta;
    s_acc[off] = c0.v;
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
    ScopedAuxInUseGuard aux_guard(ctx);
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

__device__ __forceinline__ bool dev_ext_eq(const ExtField& a, const ExtField& b) {
    return a.c0.v == b.c0.v && a.c1.v == b.c1.v && a.c2.v == b.c2.v;
}

__device__ __forceinline__ Fp dev_load_raw_fp_by_mode(const void* raw_ptr, uint8_t mode, uint64_t idx) {
    if (mode == 0U) return static_cast<const Fp*>(raw_ptr)[idx];
    if (mode <= 2U) {
        const uint64_t v = static_cast<uint64_t>(static_cast<const uint8_t*>(raw_ptr)[idx]);
        return Fp::from_raw_unchecked((mode == 2U) ? (v << 12U) : v);
    }
    if (mode == 3U) {
        return Fp::from_raw_unchecked(static_cast<uint64_t>(static_cast<const uint16_t*>(raw_ptr)[idx]));
    }
    const uint32_t u = static_cast<const uint32_t*>(raw_ptr)[idx];
    const uint64_t add = ((mode == 5U) && ((u & 0x80000000U) != 0U)) ? 0xFFFFFFFE00000001ULL : 0ULL;
    return Fp::from_raw_unchecked(static_cast<uint64_t>(u) + add);
}

__device__ __forceinline__ Fp dev_load_zc_raw_fp_mode(const void* raw_ptr,
                                                      uint8_t mode,
                                                      uint64_t valid_len,
                                                      uint64_t idx) {
    if (idx >= valid_len) return Fp::zero();
    return dev_load_raw_fp_by_mode(raw_ptr, mode, idx);
}

__device__ __forceinline__ void dev_load_zc_pair_fp_mode(const void* raw_ptr,
                                                         uint8_t mode,
                                                         uint64_t valid_len,
                                                         uint64_t j0,
                                                         bool has_lsb,
                                                         Fp& v0,
                                                         Fp& v1) {
    const uint64_t j1 = has_lsb ? (j0 + 1ULL) : j0;
    if (mode == 0U) {
        const Fp* p = static_cast<const Fp*>(raw_ptr);
        v0 = (j0 < valid_len) ? p[j0] : Fp::zero();
        v1 = has_lsb ? ((j1 < valid_len) ? p[j1] : Fp::zero()) : v0;
        return;
    }
    if (mode <= 2U) {
        const uint8_t* p = static_cast<const uint8_t*>(raw_ptr);
        const uint32_t sh = (mode == 2U) ? 12U : 0U;
        v0 = (j0 < valid_len) ? Fp::from_raw_unchecked(static_cast<uint64_t>(p[j0]) << sh) : Fp::zero();
        v1 = has_lsb ? ((j1 < valid_len) ? Fp::from_raw_unchecked(static_cast<uint64_t>(p[j1]) << sh) : Fp::zero())
                     : v0;
        return;
    }
    if (mode == 3U) {
        const uint16_t* p = static_cast<const uint16_t*>(raw_ptr);
        v0 = (j0 < valid_len) ? Fp::from_raw_unchecked(static_cast<uint64_t>(p[j0])) : Fp::zero();
        v1 = has_lsb ? ((j1 < valid_len) ? Fp::from_raw_unchecked(static_cast<uint64_t>(p[j1])) : Fp::zero()) : v0;
        return;
    }
    const uint32_t* p = static_cast<const uint32_t*>(raw_ptr);
    const uint32_t u0 = (j0 < valid_len) ? p[j0] : 0U;
    const uint64_t a0 = ((mode == 5U) && ((u0 & 0x80000000U) != 0U)) ? 0xFFFFFFFE00000001ULL : 0ULL;
    v0 = Fp::from_raw_unchecked(static_cast<uint64_t>(u0) + a0);
    if (!has_lsb) {
        v1 = v0;
    } else {
        const uint32_t u1 = (j1 < valid_len) ? p[j1] : 0U;
        const uint64_t a1 = ((mode == 5U) && ((u1 & 0x80000000U) != 0U)) ? 0xFFFFFFFE00000001ULL : 0ULL;
        v1 = Fp::from_raw_unchecked(static_cast<uint64_t>(u1) + a1);
    }
}

__device__ __forceinline__ ExtField dev_fold_ext_block(const ExtField* __restrict__ src,
                                                       size_t base,
                                                       uint32_t m,
                                                       const uint64_t* __restrict__ s_w) {
    const ExtField first = src[base];
    uint32_t j = 1U;
#pragma unroll 1
    for (; j < m; ++j) {
        if (!dev_ext_eq(src[base + j], first)) break;
    }
    if (j == m) return first;
    ExtField acc = first.is_zero() ? ExtField::zero() : (dev_load_smem_ext(s_w, 0U) * first);
#pragma unroll 1
    for (uint32_t k = 1U; k < m; ++k) {
        const ExtField v = src[base + k];
        if (!v.is_zero()) {
            acc += dev_load_smem_ext(s_w, k) * v;
        }
    }
    return acc;
}

__global__ __launch_bounds__(256) void zc_fold_multi_fp_kernel(const void* __restrict__ in_raw,
                                                               uint8_t compact_mode,
                                                               uint64_t valid_len,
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
    if (fold_bits == 2U) {
        for (size_t i = gid; i < out_len; i += stride) {
            const uint64_t base = static_cast<uint64_t>(i) << 2U;
            Fp v0 = Fp::zero(), v1 = Fp::zero(), v2 = Fp::zero(), v3 = Fp::zero();
            dev_load_zc_pair_fp_mode(in_raw, compact_mode, valid_len, base, true, v0, v1);
            dev_load_zc_pair_fp_mode(in_raw, compact_mode, valid_len, base + 2ULL, true, v2, v3);
            if (v0 == v1 && v0 == v2 && v0 == v3) {
                out_ext[i] = ExtField(v0);
                continue;
            }
            // Sum of eq weights w0+w1+w2+w3 == 1 => w0*v0 + w1*v1 + w2*v2 + w3*v3 == v0 + sum_{k=1}^3 w_k*(v_k - v0)
            ExtField acc(v0);
            if (v1 != v0) acc += dev_load_smem_ext(s_w, 1U) * (v1 - v0);
            if (v2 != v0) acc += dev_load_smem_ext(s_w, 2U) * (v2 - v0);
            if (v3 != v0) acc += dev_load_smem_ext(s_w, 3U) * (v3 - v0);
            out_ext[i] = acc;
        }
        return;
    }
    if (fold_bits == 1U) {
        for (size_t i = gid; i < out_len; i += stride) {
            const uint64_t base = static_cast<uint64_t>(i) << 1U;
            Fp v0 = Fp::zero(), v1 = Fp::zero();
            dev_load_zc_pair_fp_mode(in_raw, compact_mode, valid_len, base, true, v0, v1);
            out_ext[i] = (v0 == v1) ? ExtField(v0) : (ExtField(v0) + dev_load_smem_ext(s_w, 1U) * (v1 - v0));
        }
        return;
    }
    for (size_t i = gid; i < out_len; i += stride) {
        const uint64_t base = static_cast<uint64_t>(i) << fold_bits;
        const Fp first = dev_load_zc_raw_fp_mode(in_raw, compact_mode, valid_len, base);
        uint32_t j = 1U;
#pragma unroll 1
        for (; j < m; ++j) {
            if (dev_load_zc_raw_fp_mode(in_raw, compact_mode, valid_len, base + j) != first) break;
        }
        if (j == m) {
            out_ext[i] = ExtField(first);
            continue;
        }
        ExtField acc = (first.v != 0ULL) ? (dev_load_smem_ext(s_w, 0U) * first) : ExtField::zero();
#pragma unroll 1
        for (uint32_t k = 1U; k < m; ++k) {
            const Fp v = dev_load_zc_raw_fp_mode(in_raw, compact_mode, valid_len, base + k);
            if (v.v != 0ULL) {
                acc += dev_load_smem_ext(s_w, k) * v;
            }
        }
        out_ext[i] = acc;
    }
}

__global__ __launch_bounds__(256) void zc_lift_fold_compact_fp_kernel(const void* __restrict__ in_raw,
                                                                      uint8_t compact_mode,
                                                                      uint64_t valid_len,
                                                                      size_t half,
                                                                      ExtField challenge,
                                                                      ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const uint64_t i0 = 2ULL * static_cast<uint64_t>(i);
        Fp v0, v1;
        dev_load_zc_pair_fp_mode(in_raw, compact_mode, valid_len, i0, true, v0, v1);
        out_vals[i] = (v0 == v1) ? ExtField(v0) : (ExtField(v0) + challenge * (v1 - v0));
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
        out_ext[i] = dev_fold_ext_block(in_ext, base, m, s_w);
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
        out_vals[i] = dev_ext_eq(v0, v1) ? v0 : (v0 + challenge * (v1 - v0));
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
        out_vals[i] = (v0 == v1) ? ExtField(v0) : (ExtField(v0) + challenge * (v1 - v0));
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
            const ExtField b = p0_in[i1];
            p0_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
        }
        {
            const ExtField a = q0_in[i0];
            const ExtField b = q0_in[i1];
            q0_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
        }
        {
            const ExtField a = p1_in[i0];
            const ExtField b = p1_in[i1];
            p1_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
        }
        {
            const ExtField a = q1_in[i0];
            const ExtField b = q1_in[i1];
            q1_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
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
            const ExtField b = q0_in[i1];
            q0_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
        }
        {
            const ExtField a = q1_in[i0];
            const ExtField b = q1_in[i1];
            q1_out[i] = dev_ext_eq(a, b) ? a : (a + challenge * (b - a));
        }
    }
}

// Multi-round LSB-first MLE fold (M = 2^fold_bits <= 64) using precomputed eq(gammas) weights in SMEM.
// Single live ExtField accumulator + constant-block fast path -> guaranteed 0 B spills on sm_90a!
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
        q0_out[i] = dev_fold_ext_block(q0_in, base, m, s_w);
        q1_out[i] = dev_fold_ext_block(q1_in, base, m, s_w);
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
        p0_out[i] = dev_fold_ext_block(p0_in, base, m, s_w);
        q0_out[i] = dev_fold_ext_block(q0_in, base, m, s_w);
        p1_out[i] = dev_fold_ext_block(p1_in, base, m, s_w);
        q1_out[i] = dev_fold_ext_block(q1_in, base, m, s_w);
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

__device__ __forceinline__ ExtField dev_fold_pair_ext(const ExtField& a,
                                                      const ExtField& b,
                                                      const ExtField& g) {
    return dev_ext_eq(a, b) ? a : (a + g * (b - a));
}

__device__ __forceinline__ ExtField dev_ext_pow(ExtField base, uint64_t exp) {
    ExtField res = ExtField::one();
    while (exp != 0ULL) {
        if ((exp & 1ULL) != 0ULL) {
            res = res * base;
        }
        exp >>= 1U;
        if (exp != 0ULL) {
            base = base * base;
        }
    }
    return res;
}

// eq_hi[hi]-factored + optional (f0, c2) claim-recovery 4-array LogUp-GKR round evaluator (0 B spills!).
//   UseC2 == false: computes (f0, f1, f2) in 11 Ext*Ext muls/pair (eq_hi factored out!).
//   UseC2 == true:  computes (f0, c2, 0) in  8 Ext*Ext muls/pair (host recovers f1, f2 via cur_claim!).
template <bool UseC2>
__global__ __launch_bounds__(256, 1) void logup_gkr_round_evals_kernel(const ExtField* __restrict__ p0,
                                                                       const ExtField* __restrict__ q0,
                                                                       const ExtField* __restrict__ p1,
                                                                       const ExtField* __restrict__ q1,
                                                                       const ExtField* __restrict__ eq_lo,
                                                                       const ExtField* __restrict__ eq_hi,
                                                                       uint32_t log2_n_lo,
                                                                       uint32_t log2_chunks,
                                                                       size_t chunk_len,
                                                                       size_t num_tasks,
                                                                       ExtField lambda_k,
                                                                       ExtField* __restrict__ block_out) {
    constexpr uint32_t kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_acc[kSlots * 3U * 256U];
    __shared__ uint64_t s_wred[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        if (eq_hi[hi].is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (uint32_t s = 0U; s < kSlots * 3U; ++s) {
            s_acc[(s << 8U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const ExtField elo = eq_lo[lo];
            const size_t i0 = 2ULL * idx;
            const size_t i1 = i0 + 1ULL;

            const ExtField p0_0 = p0[i0];
            const ExtField q0_0 = q0[i0];
            const ExtField q1_0 = q1[i0];
            const ExtField p1_0 = p1[i0];
            const ExtField t0 = p0_0 + lambda_k * q0_0;
            const ExtField v0 = elo * (t0 * q1_0 + p1_0 * q0_0);
            dev_accum_smem_ext_slot(s_acc, 0U, tid, v0);

            const ExtField p0_1 = p0[i1];
            const ExtField q0_1 = q0[i1];
            const ExtField q1_1 = q1[i1];
            const ExtField p1_1 = p1[i1];
            const bool eq_all = dev_ext_eq(p0_0, p0_1) && dev_ext_eq(q0_0, q0_1) &&
                                dev_ext_eq(p1_0, p1_1) && dev_ext_eq(q1_0, q1_1);
            if constexpr (UseC2) {
                if (!eq_all) {
                    const ExtField dq0 = q0_1 - q0_0;
                    const ExtField dt = (p0_1 - p0_0) + lambda_k * dq0;
                    const ExtField c2 = dt * (q1_1 - q1_0) + (p1_1 - p1_0) * dq0;
                    dev_accum_smem_ext_slot(s_acc, 1U, tid, elo * c2);
                }
            } else {
                if (eq_all) {
                    dev_accum_smem_ext_slot(s_acc, 1U, tid, v0);
                    dev_accum_smem_ext_slot(s_acc, 2U, tid, v0);
                } else {
                    const ExtField t1 = p0_1 + lambda_k * q0_1;
                    dev_accum_smem_ext_slot(s_acc, 1U, tid, elo * (t1 * q1_1 + p1_1 * q0_1));
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
                    dev_accum_smem_ext_slot(s_acc, 2U, tid, elo * (t2 * q1_2 + p1_2 * q0_2));
                }
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            ExtField ak = dev_load_smem_ext_slot(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 8U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eq_hi[hi]);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fast unit-numerator (p0 == p1 == 1) eq_hi-factored evaluator for bottom layer rounds r >= 1:
//   UseC2 == true:  5 Ext*Ext muls/pair (lambda_k factored out of c2 -> 1.80x vs Wave 1!).
//   UseC2 == false: 8 Ext*Ext muls/pair.
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_round_evals_unit_p_kernel(const ExtField* __restrict__ q0,
                                                                           const ExtField* __restrict__ q1,
                                                                           const ExtField* __restrict__ eq_lo,
                                                                           const ExtField* __restrict__ eq_hi,
                                                                           uint32_t log2_n_lo,
                                                                           uint32_t log2_chunks,
                                                                           size_t chunk_len,
                                                                           size_t num_tasks,
                                                                           ExtField lambda_k,
                                                                           ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        if (eq_hi[hi].is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const ExtField elo = eq_lo[lo];
            const size_t i0 = 2ULL * idx;
            const size_t i1 = i0 + 1ULL;

            const ExtField q0_0 = q0[i0];
            const ExtField q1_0 = q1[i0];
            ExtField t0 = lambda_k * q0_0;
            t0.c0 += Fp::one();
            const ExtField v0 = elo * (q0_0 + t0 * q1_0);
            acc0 += v0;

            const ExtField q0_1 = q0[i1];
            const ExtField q1_1 = q1[i1];
            const bool eq_both = dev_ext_eq(q0_0, q0_1) && dev_ext_eq(q1_0, q1_1);
            if constexpr (UseC2) {
                if (!eq_both) {
                    acc1 += elo * ((q0_1 - q0_0) * (q1_1 - q1_0));
                }
            } else {
                if (eq_both) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    ExtField t1 = lambda_k * q0_1;
                    t1.c0 += Fp::one();
                    acc1 += elo * (q0_1 + t1 * q1_1);
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    acc2 += elo * (q0_2 + t2 * q1_2);
                }
            }
        }

        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            ExtField b2 = ExtField::zero();
            if constexpr (!UseC2) {
                b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                b2 = dev_warp_reduce_ext(b2);
            }
            if (lane == 0U) {
                const ExtField eh = eq_hi[hi];
                dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                if constexpr (UseC2) {
                    dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + (b1 * lambda_k) * eh);
                } else {
                    dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                    dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Single-array MSB-paired bottom-layer evaluator (reads ONLY q0; reconstructs q1 = c_aff + pair_scale * q0!).
//   50% less HBM3 reads than unit_p, and c2 = (lambda_k * pair_scale) * (q0_1 - q0_0)^2!
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_round_evals_msb_pair_kernel(
    const ExtField* __restrict__ q0,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField lambda_k,
    ExtField c_aff,
    Fp pair_scale,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const ExtField elo = eq_lo[lo];
            const size_t i0 = 2ULL * idx;
            const ExtField q0_0 = q0[i0];
            const ExtField q0_1 = q0[i0 + 1ULL];
            const ExtField q1_0 = c_aff + q0_0 * pair_scale;

            ExtField t0 = lambda_k * q0_0;
            t0.c0 += Fp::one();
            const ExtField v0 = elo * (q0_0 + t0 * q1_0);
            acc0 += v0;
            if constexpr (UseC2) {
                if (!dev_ext_eq(q0_0, q0_1)) {
                    const ExtField dq = q0_1 - q0_0;
                    acc1 += elo * (dq * dq);
                }
            } else {
                if (dev_ext_eq(q0_0, q0_1)) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    const ExtField q1_1 = c_aff + q0_1 * pair_scale;
                    ExtField t1 = lambda_k * q0_1;
                    t1.c0 += Fp::one();
                    acc1 += elo * (q0_1 + t1 * q1_1);
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = c_aff + q0_2 * pair_scale;
                    const ExtField t2 = (t1 + t1) - t0;
                    acc2 += elo * (q0_2 + t2 * q1_2);
                }
            }
        }

        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            ExtField b2 = ExtField::zero();
            if constexpr (!UseC2) {
                b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                b2 = dev_warp_reduce_ext(b2);
            }
            if (lane == 0U) {
                dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                if constexpr (UseC2) {
                    dev_store_smem_ext(s_tot, 1U,
                                       dev_load_smem_ext(s_tot, 1U) + ((b1 * lambda_k) * pair_scale) * eh);
                } else {
                    dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                    dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fused deferred resident fold(r-1) + write nxt + eval(r) for 4-array layers (eliminates 100% of eval HBM3 reads!).
// Uses 128 threads/CTA (__launch_bounds__(128, 2)) + SMEM accumulators -> guaranteed 0 B register spills on sm_90a!
template <bool UseC2>
__global__ __launch_bounds__(128, 2) void logup_gkr_fold_eval_4_kernel(
    const ExtField* __restrict__ p0_in,
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ p1_in,
    const ExtField* __restrict__ q1_in,
    ExtField fold_gamma,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    constexpr unsigned kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_acc[kSlots * 3U * 128U];
    __shared__ uint64_t s_wred[4U * 3U];
    __shared__ uint64_t s_tot[3U * 3U];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        const bool eh_nz = !eh.is_zero();
        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        if (eh_nz) {
#pragma unroll
            for (unsigned s = 0U; s < kSlots * 3U; ++s) {
                s_acc[(s << 7U) + tid] = 0ULL;
            }
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const size_t o0 = 2ULL * idx;
            const size_t o1 = o0 + 1ULL;
            const size_t s0 = 4ULL * idx;

            const ExtField p0_0 = dev_fold_pair_ext(p0_in[s0 + 0ULL], p0_in[s0 + 1ULL], fold_gamma);
            const ExtField p0_1 = dev_fold_pair_ext(p0_in[s0 + 2ULL], p0_in[s0 + 3ULL], fold_gamma);
            p0_out[o0] = p0_0;
            p0_out[o1] = p0_1;

            const ExtField q0_0 = dev_fold_pair_ext(q0_in[s0 + 0ULL], q0_in[s0 + 1ULL], fold_gamma);
            const ExtField q0_1 = dev_fold_pair_ext(q0_in[s0 + 2ULL], q0_in[s0 + 3ULL], fold_gamma);
            q0_out[o0] = q0_0;
            q0_out[o1] = q0_1;

            const ExtField p1_0 = dev_fold_pair_ext(p1_in[s0 + 0ULL], p1_in[s0 + 1ULL], fold_gamma);
            const ExtField p1_1 = dev_fold_pair_ext(p1_in[s0 + 2ULL], p1_in[s0 + 3ULL], fold_gamma);
            p1_out[o0] = p1_0;
            p1_out[o1] = p1_1;

            const ExtField q1_0 = dev_fold_pair_ext(q1_in[s0 + 0ULL], q1_in[s0 + 1ULL], fold_gamma);
            const ExtField q1_1 = dev_fold_pair_ext(q1_in[s0 + 2ULL], q1_in[s0 + 3ULL], fold_gamma);
            q1_out[o0] = q1_0;
            q1_out[o1] = q1_1;

            if (!eh_nz) continue;

            const ExtField elo = eq_lo[lo];
            const ExtField t0 = p0_0 + lambda_k * q0_0;
            const ExtField v0 = elo * (t0 * q1_0 + p1_0 * q0_0);
            const uint32_t b0 = 0U;
            {
                ExtField a0(Fp::from_raw_unchecked(s_acc[b0 + (0U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b0 + (1U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b0 + (2U << 7U) + tid]));
                a0 += v0;
                s_acc[b0 + (0U << 7U) + tid] = a0.c0.v;
                s_acc[b0 + (1U << 7U) + tid] = a0.c1.v;
                s_acc[b0 + (2U << 7U) + tid] = a0.c2.v;
            }
            const bool eq_all = dev_ext_eq(p0_0, p0_1) && dev_ext_eq(q0_0, q0_1) &&
                                dev_ext_eq(p1_0, p1_1) && dev_ext_eq(q1_0, q1_1);
            if constexpr (UseC2) {
                if (!eq_all) {
                    const ExtField dq0 = q0_1 - q0_0;
                    const ExtField dt = (p0_1 - p0_0) + lambda_k * dq0;
                    const ExtField vc = elo * (dt * (q1_1 - q1_0) + (p1_1 - p1_0) * dq0);
                    const uint32_t b1 = 3U << 7U;
                    ExtField a1(Fp::from_raw_unchecked(s_acc[b1 + (0U << 7U) + tid]),
                                Fp::from_raw_unchecked(s_acc[b1 + (1U << 7U) + tid]),
                                Fp::from_raw_unchecked(s_acc[b1 + (2U << 7U) + tid]));
                    a1 += vc;
                    s_acc[b1 + (0U << 7U) + tid] = a1.c0.v;
                    s_acc[b1 + (1U << 7U) + tid] = a1.c1.v;
                    s_acc[b1 + (2U << 7U) + tid] = a1.c2.v;
                }
            } else {
                ExtField v1 = v0;
                ExtField v2 = v0;
                if (!eq_all) {
                    const ExtField t1 = p0_1 + lambda_k * q0_1;
                    v1 = elo * (t1 * q1_1 + p1_1 * q0_1);
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
                    v2 = elo * (t2 * q1_2 + p1_2 * q0_2);
                }
                const uint32_t b1 = 3U << 7U;
                ExtField a1(Fp::from_raw_unchecked(s_acc[b1 + (0U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b1 + (1U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b1 + (2U << 7U) + tid]));
                a1 += v1;
                s_acc[b1 + (0U << 7U) + tid] = a1.c0.v;
                s_acc[b1 + (1U << 7U) + tid] = a1.c1.v;
                s_acc[b1 + (2U << 7U) + tid] = a1.c2.v;

                const uint32_t b2 = 6U << 7U;
                ExtField a2(Fp::from_raw_unchecked(s_acc[b2 + (0U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b2 + (1U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[b2 + (2U << 7U) + tid]));
                a2 += v2;
                s_acc[b2 + (0U << 7U) + tid] = a2.c0.v;
                s_acc[b2 + (1U << 7U) + tid] = a2.c1.v;
                s_acc[b2 + (2U << 7U) + tid] = a2.c2.v;
            }
        }

        if (eh_nz) {
#pragma unroll
            for (unsigned k = 0U; k < kSlots; ++k) {
                const uint32_t bk = (k * 3U) << 7U;
                ExtField ak(Fp::from_raw_unchecked(s_acc[bk + (0U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[bk + (1U << 7U) + tid]),
                            Fp::from_raw_unchecked(s_acc[bk + (2U << 7U) + tid]));
                ak = dev_warp_reduce_ext(ak);
                if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
                __syncthreads();
                if (warp == 0U) {
                    ExtField sk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                    sk = dev_warp_reduce_ext(sk);
                    if (lane == 0U) {
                        dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + sk * eh);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fused deferred resident fold(r-1) + write nxt + eval(r) for 2-array unit_p layers (0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_fold_eval_2_kernel(
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ q1_in,
    ExtField fold_gamma,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ q1_out,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        const bool eh_nz = !eh.is_zero();
        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const size_t o0 = 2ULL * idx;
            const size_t o1 = o0 + 1ULL;
            const size_t s0 = 4ULL * idx;

            const ExtField q0_0 = dev_fold_pair_ext(q0_in[s0 + 0ULL], q0_in[s0 + 1ULL], fold_gamma);
            const ExtField q0_1 = dev_fold_pair_ext(q0_in[s0 + 2ULL], q0_in[s0 + 3ULL], fold_gamma);
            q0_out[o0] = q0_0;
            q0_out[o1] = q0_1;

            const ExtField q1_0 = dev_fold_pair_ext(q1_in[s0 + 0ULL], q1_in[s0 + 1ULL], fold_gamma);
            const ExtField q1_1 = dev_fold_pair_ext(q1_in[s0 + 2ULL], q1_in[s0 + 3ULL], fold_gamma);
            q1_out[o0] = q1_0;
            q1_out[o1] = q1_1;

            if (!eh_nz) continue;

            const ExtField elo = eq_lo[lo];
            ExtField t0 = lambda_k * q0_0;
            t0.c0 += Fp::one();
            const ExtField v0 = elo * (q0_0 + t0 * q1_0);
            acc0 += v0;
            const bool eq_both = dev_ext_eq(q0_0, q0_1) && dev_ext_eq(q1_0, q1_1);
            if constexpr (UseC2) {
                if (!eq_both) {
                    acc1 += elo * ((q0_1 - q0_0) * (q1_1 - q1_0));
                }
            } else {
                if (eq_both) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    ExtField t1 = lambda_k * q0_1;
                    t1.c0 += Fp::one();
                    acc1 += elo * (q0_1 + t1 * q1_1);
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    acc2 += elo * (q0_2 + t2 * q1_2);
                }
            }
        }

        if (eh_nz) {
            acc0 = dev_warp_reduce_ext(acc0);
            acc1 = dev_warp_reduce_ext(acc1);
            if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
            if (lane == 0U) {
                dev_store_smem_ext(s_f0, warp, acc0);
                dev_store_smem_ext(s_f1, warp, acc1);
                if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
            }
            __syncthreads();
            if (warp == 0U) {
                ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
                ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
                b0 = dev_warp_reduce_ext(b0);
                b1 = dev_warp_reduce_ext(b1);
                ExtField b2 = ExtField::zero();
                if constexpr (!UseC2) {
                    b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                    b2 = dev_warp_reduce_ext(b2);
                }
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                    if constexpr (UseC2) {
                        dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + (b1 * lambda_k) * eh);
                    } else {
                        dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                        dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fused deferred resident fold(r-1) + write nxt + eval(r) for 1-array MSB-paired d0 layers (0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_fold_eval_1_msb_kernel(
    const ExtField* __restrict__ q0_in,
    ExtField fold_gamma,
    ExtField* __restrict__ q0_out,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField lambda_k,
    ExtField c_aff,
    Fp pair_scale,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        const bool eh_nz = !eh.is_zero();
        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const size_t o0 = 2ULL * idx;
            const size_t s0 = 4ULL * idx;

            const ExtField q0_0 = dev_fold_pair_ext(q0_in[s0 + 0ULL], q0_in[s0 + 1ULL], fold_gamma);
            const ExtField q0_1 = dev_fold_pair_ext(q0_in[s0 + 2ULL], q0_in[s0 + 3ULL], fold_gamma);
            q0_out[o0] = q0_0;
            q0_out[o0 + 1ULL] = q0_1;

            if (!eh_nz) continue;

            const ExtField elo = eq_lo[lo];
            const ExtField q1_0 = c_aff + q0_0 * pair_scale;
            ExtField t0 = lambda_k * q0_0;
            t0.c0 += Fp::one();
            const ExtField v0 = elo * (q0_0 + t0 * q1_0);
            acc0 += v0;
            if constexpr (UseC2) {
                if (!dev_ext_eq(q0_0, q0_1)) {
                    const ExtField dq = q0_1 - q0_0;
                    acc1 += elo * (dq * dq);
                }
            } else {
                if (dev_ext_eq(q0_0, q0_1)) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    const ExtField q1_1 = c_aff + q0_1 * pair_scale;
                    ExtField t1 = lambda_k * q0_1;
                    t1.c0 += Fp::one();
                    acc1 += elo * (q0_1 + t1 * q1_1);
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = c_aff + q0_2 * pair_scale;
                    const ExtField t2 = (t1 + t1) - t0;
                    acc2 += elo * (q0_2 + t2 * q1_2);
                }
            }
        }

        if (eh_nz) {
            acc0 = dev_warp_reduce_ext(acc0);
            acc1 = dev_warp_reduce_ext(acc1);
            if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
            if (lane == 0U) {
                dev_store_smem_ext(s_f0, warp, acc0);
                dev_store_smem_ext(s_f1, warp, acc1);
                if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
            }
            __syncthreads();
            if (warp == 0U) {
                ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
                ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
                b0 = dev_warp_reduce_ext(b0);
                b1 = dev_warp_reduce_ext(b1);
                ExtField b2 = ExtField::zero();
                if constexpr (!UseC2) {
                    b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                    b2 = dev_warp_reduce_ext(b2);
                }
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                    if constexpr (UseC2) {
                        dev_store_smem_ext(s_tot, 1U,
                                           dev_load_smem_ext(s_tot, 1U) + ((b1 * lambda_k) * pair_scale) * eh);
                    } else {
                        dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                        dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fused multi-round fold + unit-p round evaluator for Phase-B streamed rounds r >= 1 (eq_hi-factored + UseC2, 0 spills!).
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_fold_eval_multi2_kernel(
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ q1_in,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const size_t base0 = (2ULL * idx) << fold_bits;
            const size_t base1 = base0 + static_cast<size_t>(m);

            const ExtField q0_0 = dev_fold_ext_block(q0_in, base0, m, s_w);
            const ExtField q0_1 = dev_fold_ext_block(q0_in, base1, m, s_w);
            const ExtField q1_0 = dev_fold_ext_block(q1_in, base0, m, s_w);
            const ExtField q1_1 = dev_fold_ext_block(q1_in, base1, m, s_w);

            const ExtField elo = eq_lo[lo];
            ExtField t0 = lambda_k * q0_0;
            t0.c0 += Fp::one();
            const ExtField v0 = elo * (q0_0 + t0 * q1_0);
            acc0 += v0;
            const bool eq_both = dev_ext_eq(q0_0, q0_1) && dev_ext_eq(q1_0, q1_1);
            if constexpr (UseC2) {
                if (!eq_both) {
                    acc1 += elo * ((q0_1 - q0_0) * (q1_1 - q1_0));
                }
            } else {
                if (eq_both) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    ExtField t1 = lambda_k * q0_1;
                    t1.c0 += Fp::one();
                    acc1 += elo * (q0_1 + t1 * q1_1);
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    acc2 += elo * (q0_2 + t2 * q1_2);
                }
            }
        }

        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            ExtField b2 = ExtField::zero();
            if constexpr (!UseC2) {
                b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                b2 = dev_warp_reduce_ext(b2);
            }
            if (lane == 0U) {
                dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                if constexpr (UseC2) {
                    dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + (b1 * lambda_k) * eh);
                } else {
                    dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                    dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Fused multi-round fold + general 4-array round evaluator for Phase-B streamed rounds r >= 1 (eq_hi-factored + UseC2, 0 spills!).
template <bool UseC2>
__global__ __launch_bounds__(128, 2) void logup_gkr_fold_eval_multi4_kernel(
    const ExtField* __restrict__ p0_in,
    const ExtField* __restrict__ q0_in,
    const ExtField* __restrict__ p1_in,
    const ExtField* __restrict__ q1_in,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_f0[4 * 3];
    __shared__ uint64_t s_f1[4 * 3];
    __shared__ uint64_t s_f2[4 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc0 = ExtField::zero();
        ExtField acc1 = ExtField::zero();
        ExtField acc2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const size_t base0 = (2ULL * idx) << fold_bits;
            const size_t base1 = base0 + static_cast<size_t>(m);

            const ExtField q0_0 = dev_fold_ext_block(q0_in, base0, m, s_w);
            const ExtField q0_1 = dev_fold_ext_block(q0_in, base1, m, s_w);
            const ExtField p0_0 = dev_fold_ext_block(p0_in, base0, m, s_w);
            const ExtField p0_1 = dev_fold_ext_block(p0_in, base1, m, s_w);
            const ExtField q1_0 = dev_fold_ext_block(q1_in, base0, m, s_w);
            const ExtField q1_1 = dev_fold_ext_block(q1_in, base1, m, s_w);
            const ExtField p1_0 = dev_fold_ext_block(p1_in, base0, m, s_w);
            const ExtField p1_1 = dev_fold_ext_block(p1_in, base1, m, s_w);

            const ExtField elo = eq_lo[lo];
            const ExtField t0 = lambda_k * q0_0 + p0_0;
            const ExtField v0 = elo * (t0 * q1_0 + p1_0 * q0_0);
            acc0 += v0;
            const bool eq_all = dev_ext_eq(q0_0, q0_1) && dev_ext_eq(p0_0, p0_1) &&
                                dev_ext_eq(q1_0, q1_1) && dev_ext_eq(p1_0, p1_1);
            if constexpr (UseC2) {
                if (!eq_all) {
                    const ExtField dq0 = q0_1 - q0_0;
                    const ExtField dt = (p0_1 - p0_0) + lambda_k * dq0;
                    acc1 += elo * (dt * (q1_1 - q1_0) + (p1_1 - p1_0) * dq0);
                }
            } else {
                if (eq_all) {
                    acc1 += v0;
                    acc2 += v0;
                } else {
                    const ExtField t1 = lambda_k * q0_1 + p0_1;
                    acc1 += elo * (t1 * q1_1 + p1_1 * q0_1);
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
                    acc2 += elo * (t2 * q1_2 + p1_2 * q0_2);
                }
            }
        }

        acc0 = dev_warp_reduce_ext(acc0);
        acc1 = dev_warp_reduce_ext(acc1);
        if constexpr (!UseC2) acc2 = dev_warp_reduce_ext(acc2);
        if (lane == 0U) {
            dev_store_smem_ext(s_f0, warp, acc0);
            dev_store_smem_ext(s_f1, warp, acc1);
            if constexpr (!UseC2) dev_store_smem_ext(s_f2, warp, acc2);
        }
        __syncthreads();

        if (warp == 0U) {
            ExtField b0 = (lane < 4U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
            ExtField b1 = (lane < 4U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b0 = dev_warp_reduce_ext(b0);
            b1 = dev_warp_reduce_ext(b1);
            ExtField b2 = ExtField::zero();
            if constexpr (!UseC2) {
                b2 = (lane < 4U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
                b2 = dev_warp_reduce_ext(b2);
            }
            if (lane == 0U) {
                dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                if constexpr (!UseC2) {
                    dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// Pass-1 GPU Histogram Root Reduction Kernels (O(1) ExtMul reduction for U8/U16 LU[9] trees!).
__global__ __launch_bounds__(256) void logup_gkr_hist_u8_kernel(
    const uint8_t* __restrict__ data,
    uint64_t n,
    unsigned long long* __restrict__ d_hist) {
    __shared__ unsigned long long s_hist[4U][256U];
    const unsigned tid = threadIdx.x;
    const unsigned bank = tid & 3U;
#pragma unroll
    for (unsigned b = 0U; b < 4U; ++b) {
        s_hist[b][tid] = 0ULL;
    }
    __syncthreads();

    const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
    const uint64_t head = (n < ((16ULL - (addr & 15ULL)) & 15ULL)) ? n : ((16ULL - (addr & 15ULL)) & 15ULL);
    const uint64_t rem = n - head;
    const uint64_t n_vec = rem >> 4U;
    const uint64_t tail_off = head + (n_vec << 4U);
    const uint64_t tail = n - tail_off;

    if (blockIdx.x == 0U) {
        if (tid < head) {
            atomicAdd(&s_hist[0][data[tid]], 1ULL);
        }
        if (tid < tail) {
            atomicAdd(&s_hist[1][data[tail_off + tid]], 1ULL);
        }
    }

    const uint4* __restrict__ vec = reinterpret_cast<const uint4*>(data + head);
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = gid; i < n_vec; i += stride) {
        const uint4 v = vec[i];
        if ((v.x | v.y | v.z | v.w) == 0U) {
            atomicAdd(&s_hist[bank][0], 16ULL);
            continue;
        }
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned k = 0U; k < 4U; ++k) {
            const uint32_t w = words[k];
            if (w == 0U) {
                atomicAdd(&s_hist[bank][0], 4ULL);
            } else {
                atomicAdd(&s_hist[bank][w & 0xFFU], 1ULL);
                atomicAdd(&s_hist[bank][(w >> 8U) & 0xFFU], 1ULL);
                atomicAdd(&s_hist[bank][(w >> 16U) & 0xFFU], 1ULL);
                atomicAdd(&s_hist[bank][w >> 24U], 1ULL);
            }
        }
    }
    __syncthreads();

    const unsigned long long sum = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
    if (sum != 0ULL) {
        atomicAdd(d_hist + tid, sum);
    }
}

__device__ __forceinline__ void dev_emit_u16_hist_warp(uint32_t val,
                                                       bool valid,
                                                       unsigned lane,
                                                       unsigned long long* __restrict__ my_hist) {
    const unsigned vmask = __ballot_sync(0xFFFFFFFFU, valid);
    if (valid) {
        const unsigned peers = __match_any_sync(vmask, val);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        if (lane == leader) {
            atomicAdd(my_hist + val, static_cast<unsigned long long>(__popc(peers)));
        }
    }
    __syncwarp(0xFFFFFFFFU);
}

__global__ __launch_bounds__(256) void logup_gkr_hist_u16_kernel(
    const uint8_t* __restrict__ raw,
    uint64_t n,
    unsigned long long* __restrict__ d_hist_8x) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    unsigned long long* __restrict__ my_hist = d_hist_8x + (static_cast<size_t>(blockIdx.x & 7U) << 16U);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
    if ((addr & 1ULL) != 0ULL) {
        const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        const uint64_t warp_gid = gid & ~uint64_t(31ULL);
        const uint64_t aligned_n = (n + 31ULL) & ~uint64_t(31ULL);
        for (uint64_t base = warp_gid; base < aligned_n; base += stride) {
            const uint64_t i = base + lane;
            const bool valid = (i < n);
            uint32_t val = 0U;
            if (valid) {
                val = static_cast<uint32_t>(raw[2ULL * i]) | (static_cast<uint32_t>(raw[2ULL * i + 1ULL]) << 8U);
            }
            dev_emit_u16_hist_warp(val, valid, lane, my_hist);
        }
        return;
    }

    const uint16_t* __restrict__ data = reinterpret_cast<const uint16_t*>(raw);
    const uint64_t align_bytes = (16ULL - (addr & 15ULL)) & 15ULL;
    const uint64_t head = (n < (align_bytes >> 1U)) ? n : (align_bytes >> 1U);
    const uint64_t rem = n - head;
    const uint64_t n_vec = rem >> 3U;
    const uint64_t tail_off = head + (n_vec << 3U);
    const uint64_t tail = n - tail_off;

    if (blockIdx.x == 0U) {
        if (tid < head) {
            atomicAdd(my_hist + data[tid], 1ULL);
        }
        if (tid < tail) {
            atomicAdd(my_hist + data[tail_off + tid], 1ULL);
        }
    }

    const uint4* __restrict__ vec = reinterpret_cast<const uint4*>(data + head);
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t warp_gid = gid & ~uint64_t(31ULL);
    const uint64_t aligned_n_vec = (n_vec + 31ULL) & ~uint64_t(31ULL);
    for (uint64_t base = warp_gid; base < aligned_n_vec; base += stride) {
        const uint64_t i = base + lane;
        const bool valid = (i < n_vec);
        uint4 v{0U, 0U, 0U, 0U};
        if (valid) {
            v = vec[i];
        }
        const uint32_t orb = v.x | v.y | v.z | v.w;
        if (__all_sync(0xFFFFFFFFU, orb == 0U)) {
            const unsigned vmask = __ballot_sync(0xFFFFFFFFU, valid);
            if (lane == 0U && vmask != 0U) {
                atomicAdd(my_hist, static_cast<unsigned long long>(__popc(vmask)) * 8ULL);
            }
            continue;
        }
        dev_emit_u16_hist_warp(v.x & 0xFFFFU, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.x >> 16U, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.y & 0xFFFFU, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.y >> 16U, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.z & 0xFFFFU, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.z >> 16U, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.w & 0xFFFFU, valid, lane, my_hist);
        dev_emit_u16_hist_warp(v.w >> 16U, valid, lane, my_hist);
    }
}

__global__ __launch_bounds__(256) void logup_gkr_reduce_hist_bins_kernel(
    const unsigned long long* __restrict__ d_hist,
    uint32_t num_bins,
    uint32_t num_replicas,
    uint64_t pad_zeros,
    ExtField gamma,
    uint8_t gamma_is_base,
    uint8_t is_msb_pair,
    Fp pair_scale,
    ExtField* __restrict__ block_p,
    ExtField* __restrict__ block_q,
    uint32_t* __restrict__ d_pole) {
    __shared__ uint64_t s_p[256U * 3U];
    __shared__ uint64_t s_q[256U * 3U];

    const unsigned tid = threadIdx.x;
    const uint32_t bin = blockIdx.x * 256U + tid;

    ExtField my_p = ExtField::zero();
    ExtField my_q = ExtField::one();
    if (bin < num_bins) {
        uint64_t cnt = (bin == 0U) ? pad_zeros : 0ULL;
#pragma unroll 1
        for (uint32_t r = 0U; r < num_replicas; ++r) {
            cnt += static_cast<uint64_t>(d_hist[static_cast<size_t>(r) * num_bins + bin]);
        }
        if (cnt > 0ULL) {
            const Fp xv = Fp::from_raw_unchecked(static_cast<uint64_t>(bin));
            ExtField qa = gamma;
            qa.c0 -= xv;
            if (is_msb_pair != 0U) {
                const Fp yv = xv * pair_scale;
                if (gamma_is_base != 0U && (gamma.c0 == xv || gamma.c0 == yv)) {
                    atomicOr(d_pole, 1U);
                }
                ExtField qb = gamma;
                qb.c0 -= yv;
                const ExtField q_pair = qa * qb;
                const ExtField p_pair = qa + qb;
                const ExtField q_prev = (cnt == 1ULL) ? ExtField::one() : dev_ext_pow(q_pair, cnt - 1ULL);
                my_q = q_prev * q_pair;
                my_p = (p_pair * Fp::from_raw_unchecked(cnt)) * q_prev;
            } else {
                if (gamma_is_base != 0U && gamma.c0 == xv) {
                    atomicOr(d_pole, 1U);
                }
                const ExtField q_prev = (cnt == 1ULL) ? ExtField::one() : dev_ext_pow(qa, cnt - 1ULL);
                my_q = q_prev * qa;
                my_p = q_prev * Fp::from_raw_unchecked(cnt);
            }
        }
    }
    dev_store_smem_ext(s_p, tid, my_p);
    dev_store_smem_ext(s_q, tid, my_q);
    __syncthreads();

    for (unsigned stride = 128U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            const ExtField p0 = dev_load_smem_ext(s_p, tid);
            const ExtField q0 = dev_load_smem_ext(s_q, tid);
            const ExtField p1 = dev_load_smem_ext(s_p, tid + stride);
            const ExtField q1 = dev_load_smem_ext(s_q, tid + stride);
            dev_store_smem_ext(s_p, tid, p0 * q1 + p1 * q0);
            dev_store_smem_ext(s_q, tid, q0 * q1);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        block_p[blockIdx.x] = dev_load_smem_ext(s_p, 0U);
        block_q[blockIdx.x] = dev_load_smem_ext(s_q, 0U);
    }
}

__global__ __launch_bounds__(256) void logup_gkr_reduce_pairs_final_kernel(
    const ExtField* __restrict__ in_p,
    const ExtField* __restrict__ in_q,
    uint32_t count,
    ExtField* __restrict__ out_pq) {
    __shared__ uint64_t s_p[256U * 3U];
    __shared__ uint64_t s_q[256U * 3U];

    const unsigned tid = threadIdx.x;
    ExtField my_p = (tid < count) ? in_p[tid] : ExtField::zero();
    ExtField my_q = (tid < count) ? in_q[tid] : ExtField::one();
    for (uint32_t i = tid + 256U; i < count; i += 256U) {
        const ExtField p1 = in_p[i];
        const ExtField q1 = in_q[i];
        my_p = my_p * q1 + p1 * my_q;
        my_q = my_q * q1;
    }
    dev_store_smem_ext(s_p, tid, my_p);
    dev_store_smem_ext(s_q, tid, my_q);
    __syncthreads();

    for (unsigned stride = 128U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            const ExtField p0 = dev_load_smem_ext(s_p, tid);
            const ExtField q0 = dev_load_smem_ext(s_q, tid);
            const ExtField p1 = dev_load_smem_ext(s_p, tid + stride);
            const ExtField q1 = dev_load_smem_ext(s_q, tid + stride);
            dev_store_smem_ext(s_p, tid, p0 * q1 + p1 * q0);
            dev_store_smem_ext(s_q, tid, q0 * q1);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out_pq[0] = dev_load_smem_ext(s_p, 0U);
        out_pq[1] = dev_load_smem_ext(s_q, 0U);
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
    const void* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    uint64_t valid_len = ~0ULL;
    uint8_t is_fp = 0U;
    uint8_t has_lsb = 0U;
    uint8_t compact_mode = 0U;  // 0=fp64, 1=u8, 2=u8_4k, 3=u16, 4=u32, 5=i32_mod_p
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

template <uint32_t Degree, bool SkipK1>
__device__ __forceinline__ void zc_store_factored_component(uint64_t* dst, Fp a, Fp b) {
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    dst[0] = a.v;
    const Fp step = b - a;
    if constexpr (SkipK1) {
        dst[plane] = (b + step).v;
        if constexpr (Degree == 3U) dst[2U * plane] = (b + step + step).v;
    } else {
        dst[plane] = b.v;
        dst[2U * plane] = (b + step).v;
        if constexpr (Degree == 3U) dst[3U * plane] = (b + step + step).v;
    }
}

// Each warp evaluates one interpolation point. Stage every folded column pair
// once into a component-major layout, with eq_hi block-factoring and optional k=1 claim skip.
template <bool IsEqMode, uint32_t Degree, bool SkipK1>
__global__ __launch_bounds__((SkipK1 ? Degree : (Degree + 1U)) * kZcFactoredPairs, 2) void zc_factored_ext_kernel(
    const GpuZcColMeta* priv_meta, uint32_t n_priv, const GpuZcColMeta* pub_meta,
    const uint8_t* columns, uint32_t n_cols, const ZcFactoredTerm* linear, uint32_t n_linear,
    const ZcFactoredTerm* quadratic, const ZcFactoredTerm* cubic, ExtField constant,
    const ExtField* eq_lo, const ExtField* eq_hi, uint32_t log2_n_lo,
    size_t chunk_len, uint32_t log2_chunks, size_t num_tasks,
    size_t half_dom, ExtField* block_out) {
    extern __shared__ uint64_t s_values[];
    constexpr unsigned kWarps = SkipK1 ? Degree : (Degree + 1U);
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    constexpr unsigned column_stride = kWarps * plane;
    const unsigned lane = threadIdx.x & (kZcFactoredPairs - 1U);
    const unsigned w = threadIdx.x / kZcFactoredPairs;
    const unsigned pt = (SkipK1 && w >= 1U) ? (w + 1U) : w;
    ExtField acc = ExtField::zero();

    if constexpr (IsEqMode) {
        (void)half_dom;
        const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
        for (size_t task = blockIdx.x; task < num_tasks; task += gridDim.x) {
            const size_t hi = task >> log2_chunks;
            const ExtField eh = eq_hi[hi];
            if (eh.is_zero()) continue;
            const size_t lo_beg = (task & chunk_mask) * chunk_len;
            const size_t lo_end = lo_beg + chunk_len;
            const size_t hi_base = hi << log2_n_lo;
            ExtField slice_acc = ExtField::zero();
            for (size_t lo_base = lo_beg; lo_base < lo_end; lo_base += kZcFactoredPairs) {
                const size_t lo = lo_base + lane;
                const bool active = (lo < lo_end);
                if (active) {
                    const size_t i = hi_base + lo;
                    uint64_t* const columns_smem = s_values + plane;
#pragma unroll 1
                    for (uint32_t c = w; c < n_cols; c += kWarps) {
                        const uint32_t col = columns[c];
                        const auto& m = col < n_priv ? priv_meta[col] : pub_meta[col - n_priv];
                        const uint64_t j = dev_compact_bits_fast(i, m.desc) << m.has_lsb;
                        uint64_t* dst = columns_smem + c * column_stride + lane;
                        if (m.is_fp != 0U) {
                            Fp va, vb;
                            dev_load_zc_pair_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, j, m.has_lsb != 0U, va, vb);
                            zc_store_factored_component<Degree, SkipK1>(dst, va, vb);
                            for (unsigned p = 0; p < kWarps; ++p) {
                                dst[p * plane + kZcFactoredPairs] = 0ULL;
                                dst[p * plane + 2U * kZcFactoredPairs] = 0ULL;
                            }
                        } else {
                            const uint64_t j1 = j + m.has_lsb;
                            const ExtField* a = m.ext_ptr + j;
                            const ExtField* b = m.ext_ptr + j1;
                            zc_store_factored_component<Degree, SkipK1>(dst, a->c0, b->c0);
                            zc_store_factored_component<Degree, SkipK1>(dst + kZcFactoredPairs, a->c1, b->c1);
                            zc_store_factored_component<Degree, SkipK1>(dst + 2U * kZcFactoredPairs, a->c2, b->c2);
                        }
                    }
                    if (w == 0U) zc_store_factored_value(s_values, lane, eq_lo[lo]);
                }
                __syncthreads();
                if (active) {
                    const uint64_t* const vals = s_values + plane + w * plane;
                    ExtField f = constant;
#pragma unroll 1
                    for (uint32_t na = 0; na < n_linear; ++na) {
                        const auto& a = linear[na];
                        const ExtField va = zc_load_factored_value(vals + a.col * column_stride, lane);
                        if (va.is_zero()) continue;
                        ExtField fa = a.coefficient;
#pragma unroll 1
                        for (uint32_t nb = a.begin; nb < a.end; ++nb) {
                            const auto& b = quadratic[nb];
                            const ExtField vb = zc_load_factored_value(vals + b.col * column_stride, lane);
                            if (vb.is_zero()) continue;
                            ExtField fb = b.coefficient;
                            if constexpr (Degree == 3U) {
#pragma unroll 1
                                for (uint32_t nc = b.begin; nc < b.end; ++nc) {
                                    const auto& c = cubic[nc];
                                    const ExtField vc = zc_load_factored_value(vals + c.col * column_stride, lane);
                                    if (!vc.is_zero()) fb += c.coefficient * vc;
                                }
                            }
                            if (!fb.is_zero()) fa += fb * vb;
                        }
                        if (!fa.is_zero()) f += fa * va;
                    }
                    if (!f.is_zero()) {
                        f *= zc_load_factored_value(s_values, lane);
                        slice_acc += f;
                    }
                }
                __syncthreads();
            }
            acc += eh * slice_acc;
        }
    } else {
        (void)eq_lo;
        (void)eq_hi;
        (void)log2_n_lo;
        (void)chunk_len;
        (void)log2_chunks;
        (void)num_tasks;
        for (size_t base = static_cast<size_t>(blockIdx.x) * kZcFactoredPairs; base < half_dom;
             base += static_cast<size_t>(gridDim.x) * kZcFactoredPairs) {
            const size_t i = base + lane;
            if (i < half_dom) {
                uint64_t* const columns_smem = s_values;
#pragma unroll 1
                for (uint32_t c = w; c < n_cols; c += kWarps) {
                    const uint32_t col = columns[c];
                    const auto& m = col < n_priv ? priv_meta[col] : pub_meta[col - n_priv];
                    const uint64_t j = dev_compact_bits_fast(i, m.desc) << m.has_lsb;
                    uint64_t* dst = columns_smem + c * column_stride + lane;
                    if (m.is_fp != 0U) {
                        Fp va, vb;
                        dev_load_zc_pair_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, j, m.has_lsb != 0U, va, vb);
                        zc_store_factored_component<Degree, SkipK1>(dst, va, vb);
                        for (unsigned p = 0; p < kWarps; ++p) {
                            dst[p * plane + kZcFactoredPairs] = 0ULL;
                            dst[p * plane + 2U * kZcFactoredPairs] = 0ULL;
                        }
                    } else {
                        const uint64_t j1 = j + m.has_lsb;
                        const ExtField* a = m.ext_ptr + j;
                        const ExtField* b = m.ext_ptr + j1;
                        zc_store_factored_component<Degree, SkipK1>(dst, a->c0, b->c0);
                        zc_store_factored_component<Degree, SkipK1>(dst + kZcFactoredPairs, a->c1, b->c1);
                        zc_store_factored_component<Degree, SkipK1>(dst + 2U * kZcFactoredPairs, a->c2, b->c2);
                    }
                }
            }
            __syncthreads();
            if (i < half_dom) {
                const uint64_t* const vals = s_values + w * plane;
                ExtField f = constant;
#pragma unroll 1
                for (uint32_t na = 0; na < n_linear; ++na) {
                    const auto& a = linear[na];
                    const ExtField va = zc_load_factored_value(vals + a.col * column_stride, lane);
                    if (va.is_zero()) continue;
                    ExtField fa = a.coefficient;
#pragma unroll 1
                    for (uint32_t nb = a.begin; nb < a.end; ++nb) {
                        const auto& b = quadratic[nb];
                        const ExtField vb = zc_load_factored_value(vals + b.col * column_stride, lane);
                        if (vb.is_zero()) continue;
                        ExtField fb = b.coefficient;
                        if constexpr (Degree == 3U) {
#pragma unroll 1
                            for (uint32_t nc = b.begin; nc < b.end; ++nc) {
                                const auto& c = cubic[nc];
                                const ExtField vc = zc_load_factored_value(vals + c.col * column_stride, lane);
                                if (!vc.is_zero()) fb += c.coefficient * vc;
                            }
                        }
                        if (!fb.is_zero()) fa += fb * vb;
                    }
                    if (!fa.is_zero()) f += fa * va;
                }
                acc += f;
            }
            __syncthreads();
        }
    }
    acc = dev_warp_reduce_ext(acc);
    if (lane == 0U) {
        block_out[4U * blockIdx.x + pt] = acc;
        if (w == 0U) {
            if constexpr (SkipK1) block_out[4U * blockIdx.x + 1U] = ExtField::zero();
            if constexpr (Degree < 2U) block_out[4U * blockIdx.x + 2U] = ExtField::zero();
            if constexpr (Degree < 3U) block_out[4U * blockIdx.x + 3U] = ExtField::zero();
        }
    }
}

template <bool IsEqMode, uint32_t Degree, bool SkipK1>
bool zc_factored_set_smem(size_t bytes) {
    if (bytes > (24ULL << 10U)) {
        static std::atomic<bool> s_carveout_done{false};
        set_iop_smem_carveout_once(s_carveout_done, zc_factored_ext_kernel<IsEqMode, Degree, SkipK1>, 75);
    }
    if (bytes <= (48ULL << 10U)) return true;
    int device = 0, max_bytes = 0;
    check_cuda(cudaGetDevice(&device), "zc factored get device");
    if (cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (bytes > static_cast<size_t>(max_bytes)) return false;
    constexpr unsigned kWarps = SkipK1 ? Degree : (Degree + 1U);
    constexpr size_t max_required = (kZcFactoredMaxCols * kWarps + (IsEqMode ? 1U : 0U)) *
        kZcFactoredPairs * sizeof(ExtField);
    const int opt_in = std::min(max_bytes, static_cast<int>(max_required));
    if (cudaFuncSetAttribute(zc_factored_ext_kernel<IsEqMode, Degree, SkipK1>,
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
            return ExtField(dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, cidx));
        }
        if (k == 0U) return ExtField(dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx));
        if (k == 1U) return ExtField(dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx + 1ULL));
        const Fp v0 = dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx);
        const Fp v1 = dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx + 1ULL);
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
        return dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, cidx);
    }
    if (k == 0U) return dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx);
    if (k == 1U) return dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx + 1ULL);
    const Fp v0 = dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx);
    const Fp v1 = dev_load_zc_raw_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, 2ULL * cidx + 1ULL);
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

// ============================================================================
// Staged Warp-Per-Point RPN Extension Evaluator (Wave 2: 2-plane SMEM staging,
// single shared Ext*Ext multiplier, eq_hi block-factoring, SkipK1 claim recovery)
// ============================================================================
struct ZcRpnStagedProgram {
    std::vector<uint8_t> columns;
    std::vector<GpuPolyInst> prog;
    uint32_t ext_muls = 0U;
};

inline ZcRpnStagedProgram compile_zc_rpn_staged(std::span<const GpuPolyInst> prog, uint32_t n_priv) {
    ZcRpnStagedProgram out;
    constexpr uint8_t kUnmapped = 0xFFU;
    std::array<uint8_t, CudaZeroCheckSession::kMaxPrivCols + CudaZeroCheckSession::kMaxPubCols> id_map;
    id_map.fill(kUnmapped);
    out.prog.reserve(prog.size());
    for (const auto& inst : prog) {
        GpuPolyInst m = inst;
        if (inst.op == GpuPolyOp::LOAD_PRIV || inst.op == GpuPolyOp::LOAD_PUB) {
            const uint32_t raw_col = (inst.op == GpuPolyOp::LOAD_PRIV) ? inst.arg : (n_priv + inst.arg);
            if (raw_col >= id_map.size()) return {};
            if (id_map[raw_col] == kUnmapped) {
                id_map[raw_col] = static_cast<uint8_t>(out.columns.size());
                out.columns.push_back(static_cast<uint8_t>(raw_col));
            }
            m.op = GpuPolyOp::LOAD_PRIV;
            m.arg = id_map[raw_col];
        } else if (inst.op == GpuPolyOp::MUL || inst.op == GpuPolyOp::SQUARE || inst.op == GpuPolyOp::HORNER_STEP) {
            ++out.ext_muls;
        }
        out.prog.push_back(m);
    }
    return out;
}

__device__ __forceinline__ ExtField zc_load_staged_pt(
    const uint64_t* columns_smem, uint32_t col_slot, unsigned lane, unsigned pt) {
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    const uint64_t* base = columns_smem + static_cast<size_t>(col_slot) * (2U * plane);
    if (pt == 0U) return zc_load_factored_value(base, lane);
    if (pt == 1U) return zc_load_factored_value(base + plane, lane);
    const ExtField v0 = zc_load_factored_value(base, lane);
    const ExtField v1 = zc_load_factored_value(base + plane, lane);
    const ExtField d = v1 - v0;
    return (pt == 2U) ? (v1 + d) : (v1 + d + d);
}

__device__ __forceinline__ void zc_stage_col_pair(
    const GpuZcColMeta& m, size_t i, uint64_t* dst) {
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    const uint64_t j = dev_compact_bits_fast(i, m.desc) << m.has_lsb;
    if (m.is_fp != 0U) {
        Fp va, vb;
        dev_load_zc_pair_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, j, m.has_lsb != 0U, va, vb);
        dst[0] = va.v;
        dst[kZcFactoredPairs] = 0ULL;
        dst[2U * kZcFactoredPairs] = 0ULL;
        dst[plane] = vb.v;
        dst[plane + kZcFactoredPairs] = 0ULL;
        dst[plane + 2U * kZcFactoredPairs] = 0ULL;
    } else {
        const ExtField a = m.ext_ptr[j];
        const ExtField b = (m.has_lsb != 0U) ? m.ext_ptr[j + 1ULL] : a;
        dst[0] = a.c0.v;
        dst[kZcFactoredPairs] = a.c1.v;
        dst[2U * kZcFactoredPairs] = a.c2.v;
        dst[plane] = b.c0.v;
        dst[plane + kZcFactoredPairs] = b.c1.v;
        dst[plane + 2U * kZcFactoredPairs] = b.c2.v;
    }
}

__device__ __forceinline__ ExtField zc_eval_staged_rpn_pt(
    const GpuPolyInst* s_prog,
    uint32_t prog_len,
    const uint64_t* columns_smem,
    unsigned lane,
    unsigned pt) {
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
            case GpuPolyOp::LOAD_PUB:
                st.push(zc_load_staged_pt(columns_smem, inst.arg, lane, pt));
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
    return st.pop();
}

template <bool IsEqMode, uint32_t Degree, bool SkipK1>
__global__ __launch_bounds__((SkipK1 ? Degree : (Degree + 1U)) * kZcFactoredPairs, 2) void zc_rpn_staged_ext_kernel(
    const GpuZcColMeta* __restrict__ priv_meta,
    uint32_t n_priv,
    const GpuZcColMeta* __restrict__ pub_meta,
    const uint8_t* __restrict__ columns,
    uint32_t n_cols,
    const GpuPolyInst* __restrict__ prog,
    uint32_t prog_len,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    size_t chunk_len,
    uint32_t log2_chunks,
    size_t num_tasks,
    size_t half_dom,
    ExtField* __restrict__ block_out) {
    extern __shared__ uint64_t s_values[];
    constexpr unsigned kWarps = SkipK1 ? Degree : (Degree + 1U);
    constexpr unsigned plane = 3U * kZcFactoredPairs;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (kZcFactoredPairs - 1U);
    const unsigned w = tid / kZcFactoredPairs;
    const unsigned pt = (SkipK1 && w >= 1U) ? (w + 1U) : w;

    const size_t values_u64 = (static_cast<size_t>(n_cols) * 2ULL + (IsEqMode ? 1ULL : 0ULL)) * plane;
    GpuPolyInst* const s_prog = reinterpret_cast<GpuPolyInst*>(s_values + values_u64);
    const size_t prog_bytes_aligned = ((static_cast<size_t>(prog_len) * sizeof(GpuPolyInst)) + 15ULL) & ~15ULL;
    GpuZcColMeta* const s_meta = reinterpret_cast<GpuZcColMeta*>(
        reinterpret_cast<uint8_t*>(s_prog) + prog_bytes_aligned);

    for (uint32_t p = tid; p < prog_len; p += blockDim.x) {
        s_prog[p] = prog[p];
    }
    for (uint32_t c = tid; c < n_cols; c += blockDim.x) {
        const uint32_t col = columns[c];
        s_meta[c] = (col < n_priv) ? priv_meta[col] : pub_meta[col - n_priv];
    }
    __syncthreads();

    uint64_t* const columns_smem = s_values + (IsEqMode ? plane : 0U);
    ExtField acc = ExtField::zero();

    if constexpr (IsEqMode) {
        (void)half_dom;
        const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
        for (size_t task = blockIdx.x; task < num_tasks; task += gridDim.x) {
            const size_t hi = task >> log2_chunks;
            const ExtField eh = eq_hi[hi];
            if (eh.is_zero()) continue;
            const size_t lo_beg = (task & chunk_mask) * chunk_len;
            const size_t lo_end = lo_beg + chunk_len;
            const size_t hi_base = hi << log2_n_lo;
            ExtField slice_acc = ExtField::zero();
            for (size_t lo_base = lo_beg; lo_base < lo_end; lo_base += kZcFactoredPairs) {
                const size_t lo = lo_base + lane;
                const bool active = (lo < lo_end);
                if (active) {
                    const size_t i = hi_base + lo;
#pragma unroll 1
                    for (uint32_t c = w; c < n_cols; c += kWarps) {
                        uint64_t* dst = columns_smem + static_cast<size_t>(c) * (2U * plane) + lane;
                        zc_stage_col_pair(s_meta[c], i, dst);
                    }
                    if (w == 0U) zc_store_factored_value(s_values, lane, eq_lo[lo]);
                }
                __syncthreads();
                if (active) {
                    ExtField f = zc_eval_staged_rpn_pt(s_prog, prog_len, columns_smem, lane, pt);
                    f *= zc_load_factored_value(s_values, lane);
                    slice_acc += f;
                }
                __syncthreads();
            }
            acc += eh * slice_acc;
        }
    } else {
        (void)eq_lo;
        (void)eq_hi;
        (void)log2_n_lo;
        (void)chunk_len;
        (void)log2_chunks;
        (void)num_tasks;
        for (size_t base = static_cast<size_t>(blockIdx.x) * kZcFactoredPairs; base < half_dom;
             base += static_cast<size_t>(gridDim.x) * kZcFactoredPairs) {
            const size_t i = base + lane;
            if (i < half_dom) {
#pragma unroll 1
                for (uint32_t c = w; c < n_cols; c += kWarps) {
                    uint64_t* dst = columns_smem + static_cast<size_t>(c) * (2U * plane) + lane;
                    zc_stage_col_pair(s_meta[c], i, dst);
                }
            }
            __syncthreads();
            if (i < half_dom) {
                acc += zc_eval_staged_rpn_pt(s_prog, prog_len, columns_smem, lane, pt);
            }
            __syncthreads();
        }
    }

    acc = dev_warp_reduce_ext(acc);
    if (lane == 0U) {
        block_out[4U * blockIdx.x + pt] = acc;
        if (w == 0U) {
            if constexpr (SkipK1) block_out[4U * blockIdx.x + 1U] = ExtField::zero();
            if constexpr (Degree < 2U) block_out[4U * blockIdx.x + 2U] = ExtField::zero();
            if constexpr (Degree < 3U) block_out[4U * blockIdx.x + 3U] = ExtField::zero();
        }
    }
}

template <bool IsEqMode, uint32_t Degree, bool SkipK1>
bool zc_rpn_staged_set_smem(size_t bytes) {
    if (bytes <= (48ULL << 10U)) return true;
    int device = 0, max_bytes = 0;
    check_cuda(cudaGetDevice(&device), "zc rpn staged get device");
    if (cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (bytes > static_cast<size_t>(max_bytes)) return false;
    const int req_opt_in = std::min(max_bytes, static_cast<int>(bytes));
    static std::mutex s_mu;
    static std::map<int, int> s_dev_high_water;
    std::lock_guard<std::mutex> lock(s_mu);
    int& cur_high = s_dev_high_water[device];
    if (req_opt_in <= cur_high) return true;
    if (cudaFuncSetAttribute(zc_rpn_staged_ext_kernel<IsEqMode, Degree, SkipK1>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, req_opt_in) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cur_high = req_opt_in;
    return true;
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

// Load (v0, v1) ONCE per thread (supporting compact codecs U8/U8_4K/U16/U32/I32_MOD_P/FP64!) and extrapolate v2, v3!
template <uint32_t Deg>
__device__ __forceinline__ FpVec<Deg> dev_load_zc_col_fp_vec(const GpuZcColMeta& m, uint64_t x) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    Fp v0, v1;
    dev_load_zc_pair_fp_mode(m.fp_ptr, m.compact_mode, m.valid_len, cidx << m.has_lsb, m.has_lsb != 0U, v0, v1);
    FpVec<Deg> out{};
    out.v0 = v0;
    out.v1 = v1;
    if constexpr (Deg >= 2U) {
        if (m.has_lsb == 0U) {
            out.v2 = v0;
            if constexpr (Deg >= 3U) out.v3 = v0;
        } else {
            const Fp d = v1 - v0;
            out.v2 = v1 + d;
            if constexpr (Deg >= 3U) out.v3 = out.v2 + d;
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

// 1-Pass Vectorized Pure-Fp RPN Kernel (compact codecs + eq_hi factoring + has_lsb-first warp-constant cache & origin skip, 0 B spills!)
template <bool IsEqMode, uint32_t Deg>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_vec_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                 uint32_t n_priv,
                                                                 const GpuZcColMeta* __restrict__ pub_meta,
                                                                 uint32_t n_pub,
                                                                 const GpuPolyInstFp* __restrict__ prog,
                                                                 uint32_t prog_len,
                                                                 uint8_t prog_zero_at_origin,
                                                                 const ExtField* __restrict__ eq_lo,
                                                                 const ExtField* __restrict__ eq_hi,
                                                                 uint32_t log2_n_lo,
                                                                 size_t chunk_len,
                                                                 uint32_t log2_chunks,
                                                                 size_t num_tasks,
                                                                 size_t half_dom,
                                                                 ExtField* __restrict__ block_out) {
    constexpr uint32_t kAccSlots = (Deg + 1U) * (IsEqMode ? 3U : 1U);
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint8_t s_scan_order[32U];
    __shared__ uint64_t s_cval[8U][32U];
    __shared__ uint64_t s_cout[8U];
    __shared__ uint8_t s_cstate[8U];
    __shared__ uint64_t s_acc[kAccSlots * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_block_acc[4 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t n_total = n_priv + n_pub;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    if (tid < 8U) s_cstate[tid] = 0U;
    if (tid < 12U) s_block_acc[tid] = 0ULL;
    if (tid == 0U && n_total <= 32U) {
        uint32_t pos = 0U;
        for (uint32_t c = 0U; c < n_priv; ++c) {
            if (priv_meta[c].has_lsb != 0U) s_scan_order[pos++] = static_cast<uint8_t>(c);
        }
        for (uint32_t c = 0U; c < n_pub; ++c) {
            if (pub_meta[c].has_lsb != 0U) s_scan_order[pos++] = static_cast<uint8_t>(n_priv + c);
        }
        for (uint32_t c = 0U; c < n_priv; ++c) {
            if (priv_meta[c].has_lsb == 0U) s_scan_order[pos++] = static_cast<uint8_t>(c);
        }
        for (uint32_t c = 0U; c < n_pub; ++c) {
            if (pub_meta[c].has_lsb == 0U) s_scan_order[pos++] = static_cast<uint8_t>(n_priv + c);
        }
    }
    if constexpr (!IsEqMode) {
        (void)eq_lo;
        (void)eq_hi;
        (void)log2_n_lo;
        (void)chunk_len;
        (void)log2_chunks;
        (void)num_tasks;
#pragma unroll
        for (uint32_t j = 0U; j < kAccSlots; ++j) {
            s_acc[(j << 8U) + tid] = 0ULL;
        }
    } else {
        (void)half_dom;
    }
    __syncthreads();

    const size_t outer_beg = IsEqMode ? static_cast<size_t>(blockIdx.x) : 0ULL;
    const size_t outer_end = IsEqMode ? num_tasks : 1ULL;
    const size_t outer_step = IsEqMode ? static_cast<size_t>(gridDim.x) : 1ULL;
    const size_t chunk_mask = IsEqMode ? ((size_t(1) << log2_chunks) - 1ULL) : 0ULL;
    const size_t inner_step = IsEqMode ? 256ULL : (static_cast<size_t>(gridDim.x) * 256ULL);

    for (size_t task = outer_beg; task < outer_end; task += outer_step) {
        ExtField eh = ExtField::one();
        size_t hi_base = 0ULL;
        size_t lo_beg = 0ULL;
        size_t lo_end = half_dom;
        bool full_warp_ok = ((half_dom & 31ULL) == 0ULL) && (n_total > 0U) && (n_total <= 32U);
        if constexpr (IsEqMode) {
            const size_t hi = task >> log2_chunks;
            eh = eq_hi[hi];
            if (eh.is_zero()) continue;
            hi_base = hi << log2_n_lo;
            lo_beg = (task & chunk_mask) * chunk_len;
            lo_end = lo_beg + chunk_len;
            full_warp_ok = ((chunk_len & 31ULL) == 0ULL) && (n_total > 0U) && (n_total <= 32U);
#pragma unroll
            for (uint32_t j = 0U; j < kAccSlots; ++j) {
                s_acc[(j << 8U) + tid] = 0ULL;
            }
        }
        const size_t lo_init = IsEqMode ? (lo_beg + tid) : (static_cast<size_t>(blockIdx.x) * 256ULL + tid);

        for (size_t lo = lo_init; lo < lo_end; lo += inner_step) {
            const uint64_t x = static_cast<uint64_t>(hi_base + lo);
            bool warp_const = false;
            if (full_warp_ok) {
                warp_const = true;
                uint64_t any_nz_l0 = 0ULL;
                const uint8_t cstate = s_cstate[warp];
                bool cache_match = (cstate != 0U);
                uint64_t my_col_l0 = 0ULL;
#pragma unroll 1
                for (uint32_t s_idx = 0U; s_idx < n_total; ++s_idx) {
                    const uint32_t c_idx = s_scan_order[s_idx];
                    const GpuZcColMeta* mp = (c_idx < n_priv) ? &s_priv[c_idx] : &s_pub[c_idx - n_priv];
                    const uint64_t cidx = dev_compact_bits_fast(x, mp->desc);
                    Fp v0, v1;
                    dev_load_zc_pair_fp_mode(
                        mp->fp_ptr, mp->compact_mode, mp->valid_len, cidx << mp->has_lsb, mp->has_lsb != 0U, v0, v1);
                    const uint64_t l0 = __shfl_sync(0xFFFFFFFFU, v0.v, 0);
                    if (!__all_sync(0xFFFFFFFFU, (v0.v == l0) && (v1.v == l0))) {
                        warp_const = false;
                        break;
                    }
                    any_nz_l0 |= l0;
                    if (cache_match && l0 != s_cval[warp][s_idx]) cache_match = false;
                    if (lane == s_idx) my_col_l0 = l0;
                }
                if (warp_const) {
                    if (any_nz_l0 == 0ULL && prog_zero_at_origin != 0U) {
                        continue;
                    }
                    if (cache_match) {
                        if (cstate == 2U) {
                            continue;
                        }
                        const Fp cv = Fp::from_raw_unchecked(s_cout[warp]);
                        if constexpr (IsEqMode) {
                            const ExtField delta = eq_lo[lo] * cv;
                            dev_accum_smem_ext_slot(s_acc, 0U, tid, delta);
                            dev_accum_smem_ext_slot(s_acc, 1U, tid, delta);
                            if constexpr (Deg >= 2U) dev_accum_smem_ext_slot(s_acc, 2U, tid, delta);
                            if constexpr (Deg >= 3U) dev_accum_smem_ext_slot(s_acc, 3U, tid, delta);
                        } else {
                            dev_accum_smem_fp_slot(s_acc, 0U, tid, cv);
                            dev_accum_smem_fp_slot(s_acc, 1U, tid, cv);
                            if constexpr (Deg >= 2U) dev_accum_smem_fp_slot(s_acc, 2U, tid, cv);
                            if constexpr (Deg >= 3U) dev_accum_smem_fp_slot(s_acc, 3U, tid, cv);
                        }
                        continue;
                    }
                    __syncwarp(0xFFFFFFFFU);
                    if (lane < n_total) {
                        s_cval[warp][lane] = my_col_l0;
                    }
                    __syncwarp(0xFFFFFFFFU);
                }
            }

            RegStack6FpVec<Deg> st{};
            TmpBank4FpVec<Deg> tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInstFp inst = s_prog[pc];
                switch (static_cast<GpuPolyOp>(inst.op)) {
                    case GpuPolyOp::LOAD_PRIV:
                    case GpuPolyOp::LOAD_PUB: {
                        const GpuZcColMeta* mp =
                            (static_cast<GpuPolyOp>(inst.op) == GpuPolyOp::LOAD_PRIV) ? &s_priv[inst.arg] : &s_pub[inst.arg];
                        st.push(dev_load_zc_col_fp_vec<Deg>(*mp, x));
                        break;
                    }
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
            if (warp_const) {
                if (lane == 0U) {
                    s_cout[warp] = val.v0.v;
                    s_cstate[warp] = (val.v0.v == 0ULL) ? 2U : 1U;
                }
                __syncwarp(0xFFFFFFFFU);
            }
            if constexpr (IsEqMode) {
                bool any_nz = (val.v0.v != 0ULL) || (val.v1.v != 0ULL);
                if constexpr (Deg >= 2U) any_nz = any_nz || (val.v2.v != 0ULL);
                if constexpr (Deg >= 3U) any_nz = any_nz || (val.v3.v != 0ULL);
                if (any_nz) {
                    const ExtField w = eq_lo[lo];
                    if (val.v0.v != 0ULL) dev_accum_smem_ext_slot(s_acc, 0U, tid, w * val.v0);
                    if (val.v1.v != 0ULL) dev_accum_smem_ext_slot(s_acc, 1U, tid, w * val.v1);
                    if constexpr (Deg >= 2U) {
                        if (val.v2.v != 0ULL) dev_accum_smem_ext_slot(s_acc, 2U, tid, w * val.v2);
                    }
                    if constexpr (Deg >= 3U) {
                        if (val.v3.v != 0ULL) dev_accum_smem_ext_slot(s_acc, 3U, tid, w * val.v3);
                    }
                }
            } else {
                if (val.v0.v != 0ULL) dev_accum_smem_fp_slot(s_acc, 0U, tid, val.v0);
                if (val.v1.v != 0ULL) dev_accum_smem_fp_slot(s_acc, 1U, tid, val.v1);
                if constexpr (Deg >= 2U) {
                    if (val.v2.v != 0ULL) dev_accum_smem_fp_slot(s_acc, 2U, tid, val.v2);
                }
                if constexpr (Deg >= 3U) {
                    if (val.v3.v != 0ULL) dev_accum_smem_fp_slot(s_acc, 3U, tid, val.v3);
                }
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k <= Deg; ++k) {
            if constexpr (IsEqMode) {
                ExtField ak = dev_load_smem_ext_slot(s_acc, k, tid);
                ak = dev_warp_reduce_ext(ak);
                if (lane == 0U) {
                    dev_store_smem_ext(s_f0, warp, ak);
                }
                __syncthreads();
                if (warp == 0U) {
                    ExtField bk = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
                    bk = dev_warp_reduce_ext(bk);
                    if (lane == 0U) {
                        const ExtField cur = dev_load_smem_ext(s_block_acc, k);
                        dev_store_smem_ext(s_block_acc, k, cur + eh * bk);
                    }
                }
            } else {
                Fp ak = Fp::from_raw_unchecked(s_acc[(k << 8U) + tid]);
                ak = dev_warp_reduce_fp(ak);
                if (lane == 0U) {
                    s_f0[warp] = ak.v;
                }
                __syncthreads();
                if (warp == 0U) {
                    Fp bk = (lane < 8U) ? Fp::from_raw_unchecked(s_f0[lane]) : Fp::zero();
                    bk = dev_warp_reduce_fp(bk);
                    if (lane == 0U) {
                        block_out[4 * blockIdx.x + k] = ExtField(bk);
                    }
                }
            }
            __syncthreads();
        }
    }
    if constexpr (IsEqMode) {
        if (tid < 4U) {
            block_out[4 * blockIdx.x + tid] = (tid <= Deg) ? dev_load_smem_ext(s_block_acc, tid) : ExtField::zero();
        }
    } else {
        if (tid == 0U) {
            if constexpr (Deg < 2U) block_out[4 * blockIdx.x + 2] = ExtField::zero();
            if constexpr (Deg < 3U) block_out[4 * blockIdx.x + 3] = ExtField::zero();
        }
    }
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

// 1-Pass Vectorized Horner-Batched Pure-Fp Kernel (compact codecs + eq_hi factoring + has_lsb-first warp-constant cache & origin skip, 0 B spills!)
template <bool IsEqMode, uint32_t Deg>
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_horner_vec_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                        uint32_t n_priv,
                                                                        const GpuZcColMeta* __restrict__ pub_meta,
                                                                        uint32_t n_pub,
                                                                        const GpuPolyInstFp* __restrict__ prog,
                                                                        uint32_t prog_len,
                                                                        const ExtField* __restrict__ weights,
                                                                        uint32_t num_weights,
                                                                        uint8_t prog_zero_at_origin,
                                                                        const ExtField* __restrict__ eq_lo,
                                                                        const ExtField* __restrict__ eq_hi,
                                                                        uint32_t log2_n_lo,
                                                                        size_t chunk_len,
                                                                        uint32_t log2_chunks,
                                                                        size_t num_tasks,
                                                                        size_t half_dom,
                                                                        ExtField* __restrict__ block_out) {
    __shared__ GpuZcColMeta s_priv[CudaZeroCheckSession::kMaxPrivCols];
    __shared__ GpuZcColMeta s_pub[CudaZeroCheckSession::kMaxPubCols];
    __shared__ GpuPolyInstFp s_prog[CudaZeroCheckSession::kMaxProgLen];
    __shared__ uint64_t s_weights[kMaxHornerRels * 3];
    __shared__ uint8_t s_scan_order[32U];
    __shared__ uint64_t s_cval[8U][32U];
    __shared__ uint64_t s_cout[8U * 3U];
    __shared__ uint8_t s_cstate[8U];
    __shared__ uint64_t s_acc[(Deg + 1U) * 3U * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_block_acc[4 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t n_total = n_priv + n_pub;

    if (tid < n_priv) s_priv[tid] = priv_meta[tid];
    if (tid < n_pub) s_pub[tid] = pub_meta[tid];
    if (tid < prog_len) s_prog[tid] = prog[tid];
    if (tid < num_weights) dev_store_smem_ext(s_weights, tid, weights[tid]);
    if (tid < 8U) s_cstate[tid] = 0U;
    if (tid < 12U) s_block_acc[tid] = 0ULL;
    if (tid == 0U && n_total <= 32U) {
        uint32_t pos = 0U;
        for (uint32_t c = 0U; c < n_priv; ++c) {
            if (priv_meta[c].has_lsb != 0U) s_scan_order[pos++] = static_cast<uint8_t>(c);
        }
        for (uint32_t c = 0U; c < n_pub; ++c) {
            if (pub_meta[c].has_lsb != 0U) s_scan_order[pos++] = static_cast<uint8_t>(n_priv + c);
        }
        for (uint32_t c = 0U; c < n_priv; ++c) {
            if (priv_meta[c].has_lsb == 0U) s_scan_order[pos++] = static_cast<uint8_t>(c);
        }
        for (uint32_t c = 0U; c < n_pub; ++c) {
            if (pub_meta[c].has_lsb == 0U) s_scan_order[pos++] = static_cast<uint8_t>(n_priv + c);
        }
    }
    if constexpr (!IsEqMode) {
        (void)eq_lo;
        (void)eq_hi;
        (void)log2_n_lo;
        (void)chunk_len;
        (void)log2_chunks;
        (void)num_tasks;
#pragma unroll
        for (uint32_t j = 0U; j < (Deg + 1U) * 3U; ++j) {
            s_acc[(j << 8U) + tid] = 0ULL;
        }
    } else {
        (void)half_dom;
    }
    __syncthreads();

    const size_t outer_beg = IsEqMode ? static_cast<size_t>(blockIdx.x) : 0ULL;
    const size_t outer_end = IsEqMode ? num_tasks : 1ULL;
    const size_t outer_step = IsEqMode ? static_cast<size_t>(gridDim.x) : 1ULL;
    const size_t chunk_mask = IsEqMode ? ((size_t(1) << log2_chunks) - 1ULL) : 0ULL;
    const size_t inner_step = IsEqMode ? 256ULL : (static_cast<size_t>(gridDim.x) * 256ULL);

    for (size_t task = outer_beg; task < outer_end; task += outer_step) {
        ExtField eh = ExtField::one();
        size_t hi_base = 0ULL;
        size_t lo_beg = 0ULL;
        size_t lo_end = half_dom;
        bool full_warp_ok = ((half_dom & 31ULL) == 0ULL) && (n_total > 0U) && (n_total <= 32U);
        if constexpr (IsEqMode) {
            const size_t hi = task >> log2_chunks;
            eh = eq_hi[hi];
            if (eh.is_zero()) continue;
            hi_base = hi << log2_n_lo;
            lo_beg = (task & chunk_mask) * chunk_len;
            lo_end = lo_beg + chunk_len;
            full_warp_ok = ((chunk_len & 31ULL) == 0ULL) && (n_total > 0U) && (n_total <= 32U);
#pragma unroll
            for (uint32_t j = 0U; j < (Deg + 1U) * 3U; ++j) {
                s_acc[(j << 8U) + tid] = 0ULL;
            }
        }
        const size_t lo_init = IsEqMode ? (lo_beg + tid) : (static_cast<size_t>(blockIdx.x) * 256ULL + tid);

        for (size_t lo = lo_init; lo < lo_end; lo += inner_step) {
            const uint64_t x = static_cast<uint64_t>(hi_base + lo);
            bool warp_const = false;
            if (full_warp_ok) {
                warp_const = true;
                uint64_t any_nz_l0 = 0ULL;
                const uint8_t cstate = s_cstate[warp];
                bool cache_match = (cstate != 0U);
                uint64_t my_col_l0 = 0ULL;
#pragma unroll 1
                for (uint32_t s_idx = 0U; s_idx < n_total; ++s_idx) {
                    const uint32_t c_idx = s_scan_order[s_idx];
                    const GpuZcColMeta* mp = (c_idx < n_priv) ? &s_priv[c_idx] : &s_pub[c_idx - n_priv];
                    const uint64_t cidx = dev_compact_bits_fast(x, mp->desc);
                    Fp v0, v1;
                    dev_load_zc_pair_fp_mode(
                        mp->fp_ptr, mp->compact_mode, mp->valid_len, cidx << mp->has_lsb, mp->has_lsb != 0U, v0, v1);
                    const uint64_t l0 = __shfl_sync(0xFFFFFFFFU, v0.v, 0);
                    if (!__all_sync(0xFFFFFFFFU, (v0.v == l0) && (v1.v == l0))) {
                        warp_const = false;
                        break;
                    }
                    any_nz_l0 |= l0;
                    if (cache_match && l0 != s_cval[warp][s_idx]) cache_match = false;
                    if (lane == s_idx) my_col_l0 = l0;
                }
                if (warp_const) {
                    if (any_nz_l0 == 0ULL && prog_zero_at_origin != 0U) {
                        continue;
                    }
                    if (cache_match) {
                        if (cstate == 2U) {
                            continue;
                        }
                        const ExtField cv = dev_load_smem_ext(s_cout, warp);
                        const ExtField delta = IsEqMode ? (eq_lo[lo] * cv) : cv;
                        dev_accum_smem_ext_slot(s_acc, 0U, tid, delta);
                        dev_accum_smem_ext_slot(s_acc, 1U, tid, delta);
                        if constexpr (Deg >= 2U) dev_accum_smem_ext_slot(s_acc, 2U, tid, delta);
                        if constexpr (Deg >= 3U) dev_accum_smem_ext_slot(s_acc, 3U, tid, delta);
                        continue;
                    }
                    __syncwarp(0xFFFFFFFFU);
                    if (lane < n_total) {
                        s_cval[warp][lane] = my_col_l0;
                    }
                    __syncwarp(0xFFFFFFFFU);
                }
            }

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

            if (warp_const) {
                if (lane == 0U) {
                    dev_store_smem_ext(s_cout, warp, val0);
                    s_cstate[warp] = val0.is_zero() ? 2U : 1U;
                }
                __syncwarp(0xFFFFFFFFU);
            }

            if constexpr (IsEqMode) {
                bool any_nz = !val0.is_zero() || !val1.is_zero();
                if constexpr (Deg >= 2U) any_nz = any_nz || !val2.is_zero();
                if constexpr (Deg >= 3U) any_nz = any_nz || !val3.is_zero();
                if (any_nz) {
                    const ExtField w = eq_lo[lo];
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
                    if constexpr (IsEqMode) {
                        const ExtField cur = dev_load_smem_ext(s_block_acc, k);
                        dev_store_smem_ext(s_block_acc, k, cur + eh * bk);
                    } else {
                        block_out[4 * blockIdx.x + k] = bk;
                    }
                }
            }
            __syncthreads();
        }
    }
    if constexpr (IsEqMode) {
        if (tid < 4U) {
            block_out[4 * blockIdx.x + tid] = (tid <= Deg) ? dev_load_smem_ext(s_block_acc, tid) : ExtField::zero();
        }
    } else {
        if (tid == 0U) {
            if constexpr (Deg < 2U) block_out[4 * blockIdx.x + 2] = ExtField::zero();
            if constexpr (Deg < 3U) block_out[4 * blockIdx.x + 3] = ExtField::zero();
        }
    }
}

// Exact host check: does `prog` evaluate to ExtField::zero() when ALL priv/pub inputs are 0?
bool eval_gpu_poly_prog_is_zero_at_origin(std::span<const GpuPolyInst> prog) noexcept {
    std::array<ExtField, 16> stk{};
    std::array<ExtField, 4> tmps{};
    int sp = 0;
    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
            case GpuPolyOp::LOAD_PUB:
                if (sp >= 16) return false;
                stk[static_cast<size_t>(sp++)] = ExtField::zero();
                break;
            case GpuPolyOp::CONST_EXT:
                if (sp >= 16) return false;
                stk[static_cast<size_t>(sp++)] = inst.imm;
                break;
            case GpuPolyOp::CONST_FP:
                if (sp >= 16) return false;
                stk[static_cast<size_t>(sp++)] = ExtField(inst.imm.c0);
                break;
            case GpuPolyOp::ADD: {
                if (sp < 2) return false;
                const ExtField b = stk[static_cast<size_t>(--sp)];
                stk[static_cast<size_t>(sp - 1)] += b;
                break;
            }
            case GpuPolyOp::SUB: {
                if (sp < 2) return false;
                const ExtField b = stk[static_cast<size_t>(--sp)];
                stk[static_cast<size_t>(sp - 1)] -= b;
                break;
            }
            case GpuPolyOp::MUL: {
                if (sp < 2) return false;
                const ExtField b = stk[static_cast<size_t>(--sp)];
                stk[static_cast<size_t>(sp - 1)] *= b;
                break;
            }
            case GpuPolyOp::NEG:
                if (sp < 1) return false;
                stk[static_cast<size_t>(sp - 1)] = -stk[static_cast<size_t>(sp - 1)];
                break;
            case GpuPolyOp::DUP:
                if (sp < 1 || sp >= 16) return false;
                stk[static_cast<size_t>(sp)] = stk[static_cast<size_t>(sp - 1)];
                ++sp;
                break;
            case GpuPolyOp::SWAP:
                if (sp < 2) return false;
                std::swap(stk[static_cast<size_t>(sp - 1)], stk[static_cast<size_t>(sp - 2)]);
                break;
            case GpuPolyOp::SQUARE:
                if (sp < 1) return false;
                stk[static_cast<size_t>(sp - 1)] = stk[static_cast<size_t>(sp - 1)] * stk[static_cast<size_t>(sp - 1)];
                break;
            case GpuPolyOp::ONE_MINUS:
                if (sp < 1) return false;
                stk[static_cast<size_t>(sp - 1)] = ExtField::one() - stk[static_cast<size_t>(sp - 1)];
                break;
            case GpuPolyOp::SCALE_FP:
                if (sp < 1) return false;
                stk[static_cast<size_t>(sp - 1)] = stk[static_cast<size_t>(sp - 1)] * inst.imm.c0;
                break;
            case GpuPolyOp::ADD_FP:
                if (sp < 1) return false;
                stk[static_cast<size_t>(sp - 1)].c0 += inst.imm.c0;
                break;
            case GpuPolyOp::HORNER_STEP: {
                if (sp < 2) return false;
                const ExtField addv = stk[static_cast<size_t>(--sp)];
                stk[static_cast<size_t>(sp - 1)] = stk[static_cast<size_t>(sp - 1)] * inst.imm + addv;
                break;
            }
            case GpuPolyOp::STORE_TMP:
                if (sp < 1 || inst.arg >= 4U) return false;
                tmps[inst.arg] = stk[static_cast<size_t>(--sp)];
                break;
            case GpuPolyOp::LOAD_TMP:
                if (inst.arg >= 4U || sp >= 16) return false;
                stk[static_cast<size_t>(sp++)] = tmps[inst.arg];
                break;
        }
    }
    return sp == 1 && stk[0].is_zero();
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
    const void* fp_ptr = nullptr;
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
    uint8_t compact_mode = 0U;     // 0=raw fp, 1=u8, 2=u8_4k (val << 12), 3=u16, 4=u32, 5=i32_mod_p
    uint8_t is_fast_identity = 0U; // 1 iff col_mode==0, is_strip_contig==0, is_fp, !has_msb_pair, identity mask, scale=1, shift=0
    uint8_t is_fast_msb_pair = 0U; // 1 iff col_mode==0, is_strip_contig==0, is_fp, has_msb_pair==1, low-(ell-1) mask, scale=1, shifts=0
};

__device__ __forceinline__ Fp dev_load_logup_raw_fp_inbounds(const GpuLogUpColDev& c, uint64_t idx) {
    return dev_load_raw_fp_by_mode(c.fp_ptr, c.compact_mode, idx);
}

__device__ __forceinline__ Fp dev_load_logup_raw_fp(const GpuLogUpColDev& c, uint64_t idx) {
    if (idx >= c.valid_len) return Fp::zero();
    return dev_load_logup_raw_fp_inbounds(c, idx);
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
    const bool fast_lo =
        (c.is_fast_identity != 0U) || ((c.is_fast_msb_pair != 0U) && ((row_idx & c.half_mask) == 0ULL));
    const uint64_t idx =
        fast_lo
            ? row_idx
            : ((c.is_strip_contig == 1U)
                   ? static_cast<uint64_t>(strip_pos)
                   : ((c.is_strip_contig == 2U)
                          ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                          : dev_compact_bits_fast(row_idx, c.desc)));
    const Fp raw = dev_load_logup_raw_fp(c, idx);
    if (fast_lo) return raw;
    const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
    const Fp sc = hi ? c.pair_scale : c.scale;
    const Fp sh = hi ? c.pair_shift : c.shift;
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

// Exact k-leaf (k in {1, 2, 3}) unit-numerator Fp reduction via monic Fp polynomial (ZERO Ext*Ext muls!).
__device__ __forceinline__ void dev_reduce_k_unit_fp(uint32_t cnt,
                                                     Fp v0,
                                                     Fp v1,
                                                     Fp v2,
                                                     const UnitFpGammaPowers& gp,
                                                     ExtField& p_out,
                                                     ExtField& q_out) {
    if (cnt == 1U) {
        p_out = ExtField::one();
        q_out = gp.g1;
        q_out.c0 -= v0;
        return;
    }
    if (cnt == 2U) {
        const Fp s = v0 + v1;
        const Fp pr = v0 * v1;
        p_out = gp.two_g1;
        p_out.c0 -= s;
        q_out = gp.g2 - gp.g1 * s;
        q_out.c0 += pr;
        return;
    }
    const Fp a1 = -(v0 + v1);
    const Fp a0 = v0 * v1;
    const Fp c2 = a1 - v2;
    const Fp c1 = a0 - a1 * v2;
    const Fp c0 = -(a0 * v2);
    q_out = gp.g3 + gp.g2 * c2 + gp.g1 * c1;
    q_out.c0 += c0;
    p_out = gp.g2 * Fp::from_raw_unchecked(3ULL) + gp.g1 * (c2 + c2);
    p_out.c0 += c1;
}

__device__ __forceinline__ void dev_merge_frac_ext(bool& has_acc,
                                                   ExtField& acc_p,
                                                   ExtField& acc_q,
                                                   const ExtField& qp,
                                                   const ExtField& qq) {
    if (!has_acc) {
        acc_p = qp;
        acc_q = qq;
        has_acc = true;
    } else {
        const ExtField np = acc_p * qq + qp * acc_q;
        acc_q = acc_q * qq;
        acc_p = np;
    }
}

__device__ __forceinline__ bool dev_load_d2_quad_unit_fp(const GpuLogUpColDev& col0,
                                                         uint64_t r,
                                                         uint64_t half_k,
                                                         Fp& v0,
                                                         Fp& v1,
                                                         Fp& v2,
                                                         Fp& v3) {
    const uint64_t hk2 = 2ULL * half_k;
    v0 = dev_eval_logup_col_fp(col0, r, 0ULL);
    v1 = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
    if (col0.is_fast_msb_pair != 0U) {
        if ((v0.v | v1.v) == 0ULL) return false;
        v2 = v0 * col0.pair_scale;
        v3 = v1 * col0.pair_scale;
        return true;
    }
    v2 = dev_eval_logup_col_fp(col0, r + 4ULL * half_k, 0ULL);
    v3 = dev_eval_logup_col_fp(col0, r + 6ULL * half_k, 0ULL);
    return (v0.v | v1.v | v2.v | v3.v) != 0ULL;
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
                if ((v0.v | v1.v | v2.v | v3.v) == 0ULL) {
                    dev_store_smem_ext(s_p, i, gp.four_g3);
                    dev_store_smem_ext(s_q, i, gp.g4);
                } else {
                    ExtField p, q;
                    dev_reduce_4_unit_fp(v0, v1, v2, v3, gp, p, q);
                    dev_store_smem_ext(s_p, i, p);
                    dev_store_smem_ext(s_q, i, q);
                }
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

// Exact zero-leaf collapse helper for multi-leaf unit_fp reductions (no device lambdas -> 0 B spills on NVCC!).
// When CheckPole==true, checks denominator pole against gp.g1.c0 and sets *d_pole via atomicOr.
template <bool CheckPole>
__device__ __forceinline__ void dev_reduce_unit_fp_group(const GpuLogUpColDev& col0,
                                                         uint64_t child_base_row,
                                                         uint64_t row_stride,
                                                         uint32_t num_leaves,
                                                         uint32_t strip_mult,
                                                         uint32_t strip_parity,
                                                         size_t strip_take,
                                                         size_t t,
                                                         const UnitFpGammaPowers& gp,
                                                         uint8_t gamma_is_base,
                                                         const uint64_t* s_gpow,
                                                         const uint64_t* s_pzero,
                                                         uint32_t* d_pole,
                                                         ExtField& out_p,
                                                         ExtField& out_q) {
    ExtField acc_p = ExtField::zero();
    ExtField acc_q = ExtField::one();
    bool has_acc = false;
    Fp b0 = Fp::zero(), b1 = Fp::zero(), b2 = Fp::zero(), b3 = Fp::zero();
    uint32_t b_cnt = 0U;
    uint32_t z_cnt = 0U;

    if (col0.is_fast_msb_pair != 0U) {
        const uint32_t half_leaves = num_leaves >> 1U;
#pragma unroll 1
        for (uint32_t j = 0U; j < half_leaves; ++j) {
            const uint64_t r = child_base_row + static_cast<uint64_t>(j) * row_stride;
            if (r >= col0.valid_len) {
                z_cnt += 2U;
                if (z_cnt >= 64U) {
                    if constexpr (CheckPole) {
                        if (gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
                    }
                    dev_merge_frac_ext(has_acc, acc_p, acc_q,
                                       dev_load_smem_ext(s_pzero, 64U), dev_load_smem_ext(s_gpow, 64U));
                    z_cnt -= 64U;
                }
            } else {
                const Fp raw = dev_load_logup_raw_fp_inbounds(col0, r);
                if (raw.v == 0ULL) {
                    z_cnt += 2U;
                    if (z_cnt >= 64U) {
                        if constexpr (CheckPole) {
                            if (gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
                        }
                        dev_merge_frac_ext(has_acc, acc_p, acc_q,
                                           dev_load_smem_ext(s_pzero, 64U), dev_load_smem_ext(s_gpow, 64U));
                        z_cnt -= 64U;
                    }
                } else {
                    const Fp hi = raw * col0.pair_scale;
                    if constexpr (CheckPole) {
                        if (gamma_is_base != 0U && (gp.g1.c0 == raw || gp.g1.c0 == hi)) atomicOr(d_pole, 1U);
                    }
                    if (b_cnt == 0U) {
                        b0 = raw;
                        b1 = hi;
                        b_cnt = 2U;
                    } else if (b_cnt == 2U) {
                        b2 = raw;
                        b3 = hi;
                        ExtField qp, qq;
                        dev_reduce_4_unit_fp(b0, b1, b2, b3, gp, qp, qq);
                        dev_merge_frac_ext(has_acc, acc_p, acc_q, qp, qq);
                        b_cnt = 0U;
                    } else if (b_cnt == 1U) {
                        b1 = raw;
                        b2 = hi;
                        b_cnt = 3U;
                    } else {
                        b3 = raw;
                        ExtField qp, qq;
                        dev_reduce_4_unit_fp(b0, b1, b2, b3, gp, qp, qq);
                        dev_merge_frac_ext(has_acc, acc_p, acc_q, qp, qq);
                        b0 = hi;
                        b_cnt = 1U;
                    }
                }
            }
        }
    } else if (col0.is_fast_identity != 0U) {
#pragma unroll 1
        for (uint32_t j = 0U; j < num_leaves; ++j) {
            const uint64_t r = child_base_row + static_cast<uint64_t>(j) * row_stride;
            const Fp raw = (r < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r) : Fp::zero();
            if (raw.v == 0ULL) {
                ++z_cnt;
                if (z_cnt >= 64U) {
                    if constexpr (CheckPole) {
                        if (gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
                    }
                    dev_merge_frac_ext(has_acc, acc_p, acc_q,
                                       dev_load_smem_ext(s_pzero, 64U), dev_load_smem_ext(s_gpow, 64U));
                    z_cnt -= 64U;
                }
            } else {
                if constexpr (CheckPole) {
                    if (gamma_is_base != 0U && gp.g1.c0 == raw) atomicOr(d_pole, 1U);
                }
                if (b_cnt == 0U) b0 = raw;
                else if (b_cnt == 1U) b1 = raw;
                else if (b_cnt == 2U) b2 = raw;
                else b3 = raw;
                if (++b_cnt == 4U) {
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(b0, b1, b2, b3, gp, qp, qq);
                    dev_merge_frac_ext(has_acc, acc_p, acc_q, qp, qq);
                    b_cnt = 0U;
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t j = 0U; j < num_leaves; ++j) {
            const uint32_t s = strip_mult * j + strip_parity;
            const Fp v = dev_eval_logup_col_fp(col0, child_base_row + static_cast<uint64_t>(j) * row_stride,
                                               static_cast<size_t>(s) * strip_take + t);
            if (v.v == 0ULL) {
                ++z_cnt;
                if (z_cnt >= 64U) {
                    if constexpr (CheckPole) {
                        if (gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
                    }
                    dev_merge_frac_ext(has_acc, acc_p, acc_q,
                                       dev_load_smem_ext(s_pzero, 64U), dev_load_smem_ext(s_gpow, 64U));
                    z_cnt -= 64U;
                }
            } else {
                if constexpr (CheckPole) {
                    if (gamma_is_base != 0U && gp.g1.c0 == v) atomicOr(d_pole, 1U);
                }
                if (b_cnt == 0U) b0 = v;
                else if (b_cnt == 1U) b1 = v;
                else if (b_cnt == 2U) b2 = v;
                else b3 = v;
                if (++b_cnt == 4U) {
                    ExtField qp, qq;
                    dev_reduce_4_unit_fp(b0, b1, b2, b3, gp, qp, qq);
                    dev_merge_frac_ext(has_acc, acc_p, acc_q, qp, qq);
                    b_cnt = 0U;
                }
            }
        }
    }

    if (!has_acc && b_cnt == 0U && z_cnt <= 64U) {
        if constexpr (CheckPole) {
            if (z_cnt > 0U && gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
        }
        out_p = dev_load_smem_ext(s_pzero, z_cnt);
        out_q = dev_load_smem_ext(s_gpow, z_cnt);
        return;
    }
    if (b_cnt > 0U) {
        ExtField qp, qq;
        dev_reduce_k_unit_fp(b_cnt, b0, b1, b2, gp, qp, qq);
        dev_merge_frac_ext(has_acc, acc_p, acc_q, qp, qq);
    }
    if (z_cnt > 0U) {
        if constexpr (CheckPole) {
            if (gamma_is_base != 0U && gp.g1.c0.v == 0ULL) atomicOr(d_pole, 1U);
        }
        dev_merge_frac_ext(has_acc, acc_p, acc_q,
                           dev_load_smem_ext(s_pzero, z_cnt), dev_load_smem_ext(s_gpow, z_cnt));
    }
    out_p = acc_p;
    out_q = acc_q;
}

// Multi-leaf build kernel for rebuilt >= 1 (reduce_depth >= 2 -> 4..64 leaves/thread) on unit_fp.
// Exact zero-leaf collapse (z zero leaves -> (z*gamma^(z-1), gamma^z)) + 50% read cut on MSB-paired u12/u8!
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
    __shared__ uint64_t s_gpow[65U * 3U];
    __shared__ uint64_t s_pzero[65U * 3U];

    const uint32_t num_leaves = 1U << reduce_depth;
    const uint32_t max_z = (num_leaves <= 64U) ? num_leaves : 64U;
    if (threadIdx.x == 0U) {
        ExtField cur = ExtField::one();
        dev_store_smem_ext(s_gpow, 0U, cur);
        dev_store_smem_ext(s_pzero, 0U, ExtField::zero());
#pragma unroll 1
        for (uint32_t k = 1U; k <= max_z; ++k) {
            dev_store_smem_ext(s_pzero, k, cur * Fp::from_raw_unchecked(static_cast<uint64_t>(k)));
            cur = cur * gp.g1;
            dev_store_smem_ext(s_gpow, k, cur);
        }
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t base_row = strip_off + static_cast<uint64_t>(t);
        ExtField op, oq;
        dev_reduce_unit_fp_group<true>(col0, base_row, stride_elems, num_leaves, 1U, 0U, strip_take, t,
                                       gp, gamma_is_base, s_gpow, s_pzero, d_pole, op, oq);
        p_out[t] = op;
        q_out[t] = oq;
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
// Zero-leaf collapse (z zero leaves -> (z*gamma^(z-1), gamma^z)) + 50% read cut on MSB-paired u12/u8!
__global__ __launch_bounds__(256) void logup_gkr_layer_strip_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint32_t leaf_depth,
    uint64_t half_k,
    uint64_t elem_off,
    size_t elem_take,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_gpow[65U * 3U];
    __shared__ uint64_t s_pzero[65U * 3U];

    const uint32_t num_leaves = 1U << leaf_depth;
    const uint32_t max_z = (num_leaves <= 64U) ? num_leaves : 64U;
    if (threadIdx.x == 0U) {
        ExtField cur = ExtField::one();
        dev_store_smem_ext(s_gpow, 0U, cur);
        dev_store_smem_ext(s_pzero, 0U, ExtField::zero());
#pragma unroll 1
        for (uint32_t k = 1U; k <= max_z; ++k) {
            dev_store_smem_ext(s_pzero, k, cur * Fp::from_raw_unchecked(static_cast<uint64_t>(k)));
            cur = cur * gp.g1;
            dev_store_smem_ext(s_gpow, k, cur);
        }
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t two_hk = 2ULL * half_k;

    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t base_row = elem_off + static_cast<uint64_t>(t);
        ExtField op, oq;
        dev_reduce_unit_fp_group<false>(col0, base_row, two_hk, num_leaves, 2U, 0U, elem_take, t,
                                        gp, 0U, s_gpow, s_pzero, nullptr, op, oq);
        p0_out[t] = op;
        q0_out[t] = oq;
        dev_reduce_unit_fp_group<false>(col0, base_row + half_k, two_hk, num_leaves, 2U, 1U, elem_take, t,
                                        gp, 0U, s_gpow, s_pzero, nullptr, op, oq);
        p1_out[t] = op;
        q1_out[t] = oq;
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
        Fp v0, v1;
        if (col0.is_fast_msb_pair != 0U) {
            v0 = (i0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, i0) : Fp::zero();
            v1 = (v0.v == 0ULL) ? Fp::zero() : (v0 * col0.pair_scale);
        } else if (col0.is_fast_identity != 0U) {
            const uint64_t i1 = i0 + half;
            v0 = (i0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, i0) : Fp::zero();
            v1 = (i1 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, i1) : Fp::zero();
        } else {
            const uint64_t i1 = i0 + half;
            v0 = dev_eval_logup_col_fp(col0, i0, t);
            v1 = dev_eval_logup_col_fp(col0, i1, strip_take + t);
        }
        if (gamma_is_base != 0U && (gamma.c0 == v0 || gamma.c0 == v1)) {
            atomicOr(d_pole, 1U);
        }
        if ((v0.v | v1.v) == 0ULL) {
            p_out[t] = two_gamma;
            q_out[t] = gamma2;
            continue;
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

template <unsigned Stride>
__device__ __forceinline__ void dev_accum_smem_ext_slot_n(uint64_t* s_acc,
                                                          uint32_t slot,
                                                          unsigned tid,
                                                          const ExtField& v) {
    const uint32_t base = slot * 3U * Stride;
    ExtField a(Fp::from_raw_unchecked(s_acc[base + 0U * Stride + tid]),
               Fp::from_raw_unchecked(s_acc[base + 1U * Stride + tid]),
               Fp::from_raw_unchecked(s_acc[base + 2U * Stride + tid]));
    a += v;
    s_acc[base + 0U * Stride + tid] = a.c0.v;
    s_acc[base + 1U * Stride + tid] = a.c1.v;
    s_acc[base + 2U * Stride + tid] = a.c2.v;
}

template <unsigned Stride>
__device__ __forceinline__ ExtField dev_load_smem_ext_slot_n(const uint64_t* s_acc,
                                                             uint32_t slot,
                                                             unsigned tid) {
    const uint32_t base = slot * 3U * Stride;
    return ExtField(Fp::from_raw_unchecked(s_acc[base + 0U * Stride + tid]),
                    Fp::from_raw_unchecked(s_acc[base + 1U * Stride + tid]),
                    Fp::from_raw_unchecked(s_acc[base + 2U * Stride + tid]));
}

template <unsigned Stride>
__device__ __forceinline__ void dev_store_smem_ext_slot_n(uint64_t* s_acc,
                                                          uint32_t slot,
                                                          unsigned tid,
                                                          const ExtField& v) {
    const uint32_t base = slot * 3U * Stride;
    s_acc[base + 0U * Stride + tid] = v.c0.v;
    s_acc[base + 1U * Stride + tid] = v.c1.v;
    s_acc[base + 2U * Stride + tid] = v.c2.v;
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Evaluator directly from Fp (ZERO strip allocs/writes, eq_hi-factored!).
//   F(gamma - u, gamma - w) = C0 + (-C1*(u + w) + C2*(u * w))
//   ZERO Ext*Ext muls inside inner lo-loop; MSB-pair factors (1+s, s) to epilogue!
__global__ __launch_bounds__(256) void logup_gkr_bottom_r0_eval_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_elems,
    uint64_t elem_off,
    size_t strip_pairs,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField c1,
    ExtField c2,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_c[2 * 3];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    const bool fast_msb = (col0.is_fast_msb_pair != 0U);
    if (tid == 0U) {
        if (fast_msb) {
            dev_store_smem_ext(s_c, 0U, c1 * (Fp::one() + col0.pair_scale));
            dev_store_smem_ext(s_c, 1U, c2 * col0.pair_scale);
        } else {
            dev_store_smem_ext(s_c, 0U, c1);
            dev_store_smem_ext(s_c, 1U, c2);
        }
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    const size_t elem_take = 2ULL * strip_pairs;

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

        ExtField acc_s0 = ExtField::zero();
        ExtField acc_p0 = ExtField::zero();
        ExtField acc_s1 = ExtField::zero();
        ExtField acc_p1 = ExtField::zero();
        ExtField acc_p2 = ExtField::zero();

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t t = hi_base | lo;
            const size_t sp0 = 2ULL * t;
            const size_t sp1 = sp0 + 1ULL;
            const uint64_t r0 = elem_off + static_cast<uint64_t>(sp0);
            const uint64_t r1 = r0 + 1ULL;

            Fp s0, p0, s1, p1, p2;
            if (fast_msb) {
                const Fp u0 = (r0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0) : Fp::zero();
                const Fp u1 = (r1 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1) : Fp::zero();
                if ((u0.v | u1.v) == 0ULL) continue;
                s0 = u0;
                p0 = u0 * u0;
                s1 = u1;
                p1 = u1 * u1;
                const Fp u2 = (u1 + u1) - u0;
                p2 = u2 * u2;
            } else {
                Fp u0, u1, w0, w1;
                if (col0.is_fast_identity != 0U) {
                    u0 = (r0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0) : Fp::zero();
                    u1 = (r1 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1) : Fp::zero();
                    const uint64_t r0h = r0 + half_elems;
                    const uint64_t r1h = r1 + half_elems;
                    w0 = (r0h < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0h) : Fp::zero();
                    w1 = (r1h < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1h) : Fp::zero();
                } else {
                    u0 = dev_eval_logup_col_fp(col0, r0, sp0);
                    u1 = dev_eval_logup_col_fp(col0, r1, sp1);
                    w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
                    w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);
                }
                if ((u0.v | u1.v | w0.v | w1.v) == 0ULL) continue;
                s0 = u0 + w0;
                p0 = u0 * w0;
                s1 = u1 + w1;
                p1 = u1 * w1;
                const Fp u2 = (u1 + u1) - u0;
                const Fp w2 = (w1 + w1) - w0;
                p2 = u2 * w2;
            }

            const ExtField elo = eq_lo[lo];
            if (s0.v != 0ULL) acc_s0 += elo * s0;
            if (p0.v != 0ULL) acc_p0 += elo * p0;
            if (s1.v != 0ULL) acc_s1 += elo * s1;
            if (p1.v != 0ULL) acc_p1 += elo * p1;
            if (p2.v != 0ULL) acc_p2 += elo * p2;
        }

        acc_s0 = dev_warp_reduce_ext(acc_s0);
        acc_p0 = dev_warp_reduce_ext(acc_p0);
        acc_s1 = dev_warp_reduce_ext(acc_s1);
        acc_p1 = dev_warp_reduce_ext(acc_p1);
        acc_p2 = dev_warp_reduce_ext(acc_p2);

        if (lane == 0U) {
            const ExtField sc1 = dev_load_smem_ext(s_c, 0U);
            const ExtField sc2 = dev_load_smem_ext(s_c, 1U);
            const ExtField acc_s2_w = (acc_s1 + acc_s1) - acc_s0;
            dev_store_smem_ext(s_f0, warp, sc2 * acc_p0 - sc1 * acc_s0);
            dev_store_smem_ext(s_f1, warp, sc2 * acc_p1 - sc1 * acc_s1);
            dev_store_smem_ext(s_f2, warp, sc2 * acc_p2 - sc1 * acc_s2_w);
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
                dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + b0 * eh);
                dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + b1 * eh);
                dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + b2 * eh);
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Bottom-Layer (k == ell - 1) Round 0 Fold directly from Fp (0 Ext*Ext; skips q1 when q1_out == nullptr!).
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

        Fp u0, u1, w0 = Fp::zero(), w1 = Fp::zero();
        if (col0.is_fast_msb_pair != 0U) {
            u0 = (r0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0) : Fp::zero();
            u1 = (r1 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1) : Fp::zero();
            if ((u0.v | u1.v) == 0ULL) {
                q0_out[t] = gamma;
                if (q1_out != nullptr) q1_out[t] = gamma;
                continue;
            }
            if (q1_out != nullptr) {
                w0 = u0 * col0.pair_scale;
                w1 = u1 * col0.pair_scale;
            }
        } else if (col0.is_fast_identity != 0U) {
            u0 = (r0 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0) : Fp::zero();
            u1 = (r1 < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1) : Fp::zero();
            const uint64_t r0h = r0 + half_elems;
            const uint64_t r1h = r1 + half_elems;
            w0 = (r0h < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r0h) : Fp::zero();
            w1 = (r1h < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r1h) : Fp::zero();
        } else {
            u0 = dev_eval_logup_col_fp(col0, r0, sp0);
            u1 = dev_eval_logup_col_fp(col0, r1, sp1);
            w0 = dev_eval_logup_col_fp(col0, r0 + half_elems, elem_take + sp0);
            w1 = dev_eval_logup_col_fp(col0, r1 + half_elems, elem_take + sp1);
        }

        ExtField o0 = (u0 == u1) ? gamma : (gamma + gamma_r * (u0 - u1));
        o0.c0 -= u0;
        q0_out[t] = o0;
        if (q1_out != nullptr) {
            ExtField o1 = (w0 == w1) ? gamma : (gamma + gamma_r * (w0 - w1));
            o1.c0 -= w0;
            q1_out[t] = o1;
        }
    }
}

// FUSED Bottom-Layer (k == ell - 1) Multi-Round (r >= 1) Evaluator directly from Fp (eq_hi-factored + UseC2, 0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(256) void logup_gkr_bottom_fold_eval_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_elems,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    ExtField gamma,
    ExtField lambda_k,
    ExtField c0_zero,
    ExtField* __restrict__ block_out) {
    constexpr unsigned kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_gl[3 * 3];
    __shared__ uint64_t s_acc[kSlots * 3U * 256U];
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_gl, 0U, gamma);
        dev_store_smem_ext(s_gl, 1U, lambda_k);
        dev_store_smem_ext(s_gl, 2U, c0_zero);
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < kSlots * 3U; ++s) {
            s_acc[(s << 8U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
            const uint64_t base1 = base0 + static_cast<uint64_t>(m);

            ExtField s00 = ExtField::zero();
            ExtField s01 = ExtField::zero();
            ExtField s10 = ExtField::zero();
            ExtField s11 = ExtField::zero();
            uint64_t any_raw = 0ULL;
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const Fp u0 = dev_eval_logup_col_fp(col0, base0 + j, 0ULL);
                const Fp u1 = dev_eval_logup_col_fp(col0, base1 + j, 0ULL);
                if (col0.is_fast_msb_pair != 0U) {
                    const uint64_t orb = u0.v | u1.v;
                    any_raw |= orb;
                    if (orb != 0ULL) {
                        const ExtField ew = dev_load_smem_ext(s_w, j);
                        if (u0.v != 0ULL) s00 += ew * u0;
                        if (u1.v != 0ULL) s01 += ew * u1;
                    }
                } else {
                    const Fp w0 = dev_eval_logup_col_fp(col0, base0 + half_elems + j, 0ULL);
                    const Fp w1 = dev_eval_logup_col_fp(col0, base1 + half_elems + j, 0ULL);
                    const uint64_t orb = u0.v | u1.v | w0.v | w1.v;
                    any_raw |= orb;
                    if (orb != 0ULL) {
                        const ExtField ew = dev_load_smem_ext(s_w, j);
                        if (u0.v != 0ULL) s00 += ew * u0;
                        if (u1.v != 0ULL) s01 += ew * u1;
                        if (w0.v != 0ULL) s10 += ew * w0;
                        if (w1.v != 0ULL) s11 += ew * w1;
                    }
                }
            }
            if (any_raw == 0ULL) continue;
            if (col0.is_fast_msb_pair != 0U) {
                s10 = s00 * col0.pair_scale;
                s11 = s01 * col0.pair_scale;
            }

            {
                const ExtField sg = dev_load_smem_ext(s_gl, 0U);
                s00 = sg - s00;
                s01 = sg - s01;
                s10 = sg - s10;
                s11 = sg - s11;
            }
            const ExtField elo = eq_lo[lo];
            const ExtField slam = dev_load_smem_ext(s_gl, 1U);
            const ExtField sc0 = dev_load_smem_ext(s_gl, 2U);
            ExtField t0 = slam * s00;
            t0.c0 += Fp::one();
            dev_accum_smem_ext_slot_n<256U>(s_acc, 0U, tid, elo * ((s00 + t0 * s10) - sc0));
            if constexpr (UseC2) {
                if (!(dev_ext_eq(s00, s01) && dev_ext_eq(s10, s11))) {
                    dev_accum_smem_ext_slot_n<256U>(s_acc, 1U, tid, elo * ((s01 - s00) * (s11 - s10)));
                }
            } else {
                ExtField t1 = slam * s01;
                t1.c0 += Fp::one();
                dev_accum_smem_ext_slot_n<256U>(s_acc, 1U, tid, elo * ((s01 + t1 * s11) - sc0));
                dev_accum_smem_ext_slot_n<256U>(
                    s_acc, 2U, tid,
                    elo * ((((s01 + s01) - s00) + ((t1 + t1) - t0) * ((s11 + s11) - s10)) - sc0));
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            ExtField ak = dev_load_smem_ext_slot_n<256U>(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) {
                dev_store_smem_ext(s_f0, warp, ak);
            }
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    if constexpr (UseC2) {
                        if (k == 1U) bk = bk * dev_load_smem_ext(s_gl, 1U);
                    }
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eh);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Bottom-Layer (k == ell - 1) Multi-Round Fold (S >= 2) directly from Fp (skips q1 when q1_out == nullptr!).
__global__ __launch_bounds__(256) void logup_gkr_bottom_fold_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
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
        if (col0.is_fast_msb_pair != 0U) {
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const uint64_t r = base + j;
                const Fp u = (r < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r) : Fp::zero();
                if (u.v != 0ULL) s0 += dev_load_smem_ext(s_w, j) * u;
            }
            q0_out[t] = gamma - s0;
            if (q1_out != nullptr) q1_out[t] = gamma - s0 * col0.pair_scale;
        } else if (col0.is_fast_identity != 0U) {
            ExtField s1 = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const uint64_t r = base + j;
                const uint64_t rh = r + half_elems;
                const Fp u = (r < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, r) : Fp::zero();
                const Fp w = (rh < col0.valid_len) ? dev_load_logup_raw_fp_inbounds(col0, rh) : Fp::zero();
                if ((u.v | w.v) != 0ULL) {
                    const ExtField ew = dev_load_smem_ext(s_w, j);
                    if (u.v != 0ULL) s0 += ew * u;
                    if (w.v != 0ULL) s1 += ew * w;
                }
            }
            q0_out[t] = gamma - s0;
            if (q1_out != nullptr) q1_out[t] = gamma - s1;
        } else {
            ExtField s1 = ExtField::zero();
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const Fp u = dev_eval_logup_col_fp(col0, base + j, 0ULL);
                const Fp w = dev_eval_logup_col_fp(col0, base + half_elems + j, 0ULL);
                if ((u.v | w.v) != 0ULL) {
                    const ExtField ew = dev_load_smem_ext(s_w, j);
                    if (u.v != 0ULL) s0 += ew * u;
                    if (w.v != 0ULL) s1 += ew * w;
                }
            }
            q0_out[t] = gamma - s0;
            if (q1_out != nullptr) q1_out[t] = gamma - s1;
        }
    }
}

__device__ __forceinline__ bool dev_load_d1_pair_unit_fp(const GpuLogUpColDev& col0,
                                                         uint64_t r,
                                                         uint64_t hk2,
                                                         Fp& a,
                                                         Fp& b) {
    a = dev_eval_logup_col_fp(col0, r, 0ULL);
    if (col0.is_fast_msb_pair != 0U) {
        if (a.v == 0ULL) {
            b = Fp::zero();
            return false;
        }
        b = a * col0.pair_scale;
        return true;
    }
    b = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
    return (a.v | b.v) != 0ULL;
}

// MONIC PURE-Fp ZERO-ExtMul Depth-1 (k == ell - 2, leaf_depth == 1) Round 0 Evaluator (0 B spills!).
//   Q_X(g) = q0_X(g)*q1_X(g) = g^4 + c3(X)g^3 + c2(X)g^2 + c1(X)g + c0(X), P_X(g) = Q_X'(g)
//   F(X) - c_zero = sum_{m=0}^3 K_m * c_m(X) where K_m = m*g^{m-1} + lam*g^m, c3(2) = 2*c3(1) - c3(0).
//   Inner loop: 0 Ext*Ext muls (11 Ext*Fp slots in 33 KiB SMEM @ blockDim.x=128) + eq_hi factored out!
__global__ __launch_bounds__(128, 2) void logup_gkr_d1_eval_r0_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_k[4U * 3U];
    __shared__ uint64_t s_acc[11U * 3U * 128U];
    __shared__ uint64_t s_wred[4U * 3U];
    __shared__ uint64_t s_tot[3U * 3U];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    const uint64_t hk2 = 2ULL * half_k;

    if (tid == 0U) {
        // K_m = m * g^{m-1} + lambda_k * g^m
        dev_store_smem_ext(s_k, 0U, lambda_k);
        ExtField k1 = lambda_k * gp.g1;
        k1.c0 += Fp::one();
        dev_store_smem_ext(s_k, 1U, k1);
        dev_store_smem_ext(s_k, 2U, gp.two_g1 + lambda_k * gp.g2);
        dev_store_smem_ext(s_k, 3U, gp.g2 * Fp::from_raw_unchecked(3ULL) + lambda_k * gp.g3);
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < 33U; ++s) {
            s_acc[(s << 7U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t r0 = static_cast<uint64_t>(2ULL * idx);
            const uint64_t r1 = r0 + 1ULL;

            Fp a, b;
            bool any_nz = false;
            Fp s00 = Fp::zero(), m00 = Fp::zero();
            if (dev_load_d1_pair_unit_fp(col0, r0, hk2, a, b)) {
                any_nz = true;
                s00 = -(a + b);
                m00 = a * b;
            }
            Fp s01 = Fp::zero(), m01 = Fp::zero();
            if (dev_load_d1_pair_unit_fp(col0, r1, hk2, a, b)) {
                any_nz = true;
                s01 = -(a + b);
                m01 = a * b;
            }
            Fp s10 = Fp::zero(), m10 = Fp::zero();
            if (dev_load_d1_pair_unit_fp(col0, r0 + half_k, hk2, a, b)) {
                any_nz = true;
                s10 = -(a + b);
                m10 = a * b;
            }
            Fp s11 = Fp::zero(), m11 = Fp::zero();
            if (dev_load_d1_pair_unit_fp(col0, r1 + half_k, hk2, a, b)) {
                any_nz = true;
                s11 = -(a + b);
                m11 = a * b;
            }
            if (!any_nz) continue;

            const ExtField elo = eq_lo[lo];

            // X = 0
            {
                const Fp c3 = s00 + s10;
                const Fp c2 = m00 + m10 + s00 * s10;
                const Fp c1 = m00 * s10 + s00 * m10;
                const Fp c0 = m00 * m10;
                if (c3.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 0U, tid, elo * c3);
                if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * c2);
                if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 2U, tid, elo * c1);
                if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 3U, tid, elo * c0);
            }
            // X = 1
            {
                const Fp c3 = s01 + s11;
                const Fp c2 = m01 + m11 + s01 * s11;
                const Fp c1 = m01 * s11 + s01 * m11;
                const Fp c0 = m01 * m11;
                if (c3.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 4U, tid, elo * c3);
                if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 5U, tid, elo * c2);
                if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 6U, tid, elo * c1);
                if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 7U, tid, elo * c0);
            }
            // X = 2 (c3(2) = 2*c3(1) - c3(0) is linear!)
            {
                const Fp s02 = (s01 + s01) - s00;
                const Fp m02 = (m01 + m01) - m00;
                const Fp s12 = (s11 + s11) - s10;
                const Fp m12 = (m11 + m11) - m10;
                const Fp c2 = m02 + m12 + s02 * s12;
                const Fp c1 = m02 * s12 + s02 * m12;
                const Fp c0 = m02 * m12;
                if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 8U, tid, elo * c2);
                if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 9U, tid, elo * c1);
                if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_acc, 10U, tid, elo * c0);
            }
        }

        ExtField f0 = ExtField::zero();
        ExtField f1 = ExtField::zero();
        ExtField f2 = ExtField::zero();
        ExtField c3_0_sum = ExtField::zero();
#pragma unroll 1
        for (uint32_t slot = 0U; slot < 11U; ++slot) {
            ExtField ak = dev_load_smem_ext_slot_n<128U>(s_acc, slot, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField sk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                sk = dev_warp_reduce_ext(sk);
                if (lane == 0U) {
                    if (slot < 4U) {
                        const uint32_t m = 3U - slot;
                        if (slot == 0U) c3_0_sum = sk;
                        f0 += sk * dev_load_smem_ext(s_k, m);
                    } else if (slot < 8U) {
                        const uint32_t m = 7U - slot;
                        const ExtField km = dev_load_smem_ext(s_k, m);
                        f1 += sk * km;
                        if (slot == 4U) {
                            f2 += ((sk + sk) - c3_0_sum) * km;
                        }
                    } else {
                        const uint32_t m = 10U - slot;
                        f2 += sk * dev_load_smem_ext(s_k, m);
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0U) {
            dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + f0 * eh);
            dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + f1 * eh);
            dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + f2 * eh);
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = dev_load_smem_ext(s_tot, 2U);
    }
}

__device__ __forceinline__ bool dev_fold_d1_child_unit_fp(const GpuLogUpColDev& col0,
                                                          uint64_t base_r,
                                                          uint64_t hk2,
                                                          uint32_t m,
                                                          const uint64_t* s_w,
                                                          ExtField& sa_out,
                                                          ExtField& pa_out) {
    ExtField sa = ExtField::zero();
    ExtField pa = ExtField::zero();
    bool any_nz = false;
#pragma unroll 1
    for (uint32_t j = 0U; j < m; ++j) {
        Fp a, b;
        if (!dev_load_d1_pair_unit_fp(col0, base_r + j, hk2, a, b)) continue;
        any_nz = true;
        const ExtField ew = dev_load_smem_ext(s_w, j);
        const Fp sm = a + b;
        const Fp pr = a * b;
        if (sm.v != 0ULL) sa += ew * sm;
        if (pr.v != 0ULL) pa += ew * pr;
    }
    sa_out = sa;
    pa_out = pa;
    return any_nz;
}

// FUSED Depth-1 (k == ell - 2, leaf_depth == 1) Multi-Round (r >= 1) Evaluator (eq_hi-factored + UseC2, 0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(128, 2) void logup_gkr_d1_fold_eval_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField c_zero,
    ExtField* __restrict__ block_out) {
    constexpr unsigned kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_gp[6 * 3];
    __shared__ uint64_t s_acc[kSlots * 3U * 128U];
    __shared__ uint64_t s_wred[4 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    const uint64_t hk2 = 2ULL * half_k;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_gp, 0U, gp.g1);
        dev_store_smem_ext(s_gp, 1U, gp.g2);
        dev_store_smem_ext(s_gp, 2U, gp.two_g1);
        dev_store_smem_ext(s_gp, 3U, lambda_k);
        dev_store_smem_ext(s_gp, 4U, c_zero);
        dev_store_smem_ext(s_gp, 5U, lambda_k * gp.g2 + gp.two_g1);
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < kSlots * 3U; ++s) {
            s_acc[(s << 7U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
            const uint64_t base1 = base0 + static_cast<uint64_t>(m);

            bool any_nz = false;
            ExtField q0_0, t0;
            {
                ExtField sa, pa;
                if (!dev_fold_d1_child_unit_fp(col0, base0, hk2, m, s_w, sa, pa)) {
                    q0_0 = dev_load_smem_ext(s_gp, 1U);
                    t0 = dev_load_smem_ext(s_gp, 5U);
                } else {
                    any_nz = true;
                    q0_0 = dev_load_smem_ext(s_gp, 1U) - dev_load_smem_ext(s_gp, 0U) * sa + pa;
                    t0 = dev_load_smem_ext(s_gp, 3U) * q0_0 + (dev_load_smem_ext(s_gp, 2U) - sa);
                }
            }
            ExtField q0_1, t1;
            {
                ExtField sa, pa;
                if (!dev_fold_d1_child_unit_fp(col0, base1, hk2, m, s_w, sa, pa)) {
                    q0_1 = dev_load_smem_ext(s_gp, 1U);
                    t1 = dev_load_smem_ext(s_gp, 5U);
                } else {
                    any_nz = true;
                    q0_1 = dev_load_smem_ext(s_gp, 1U) - dev_load_smem_ext(s_gp, 0U) * sa + pa;
                    t1 = dev_load_smem_ext(s_gp, 3U) * q0_1 + (dev_load_smem_ext(s_gp, 2U) - sa);
                }
            }
            ExtField q1_0, p1_0;
            {
                ExtField sa, pa;
                if (!dev_fold_d1_child_unit_fp(col0, base0 + half_k, hk2, m, s_w, sa, pa)) {
                    q1_0 = dev_load_smem_ext(s_gp, 1U);
                    p1_0 = dev_load_smem_ext(s_gp, 2U);
                } else {
                    any_nz = true;
                    q1_0 = dev_load_smem_ext(s_gp, 1U) - dev_load_smem_ext(s_gp, 0U) * sa + pa;
                    p1_0 = dev_load_smem_ext(s_gp, 2U) - sa;
                }
            }
            ExtField q1_1, p1_1;
            {
                ExtField sa, pa;
                if (!dev_fold_d1_child_unit_fp(col0, base1 + half_k, hk2, m, s_w, sa, pa)) {
                    q1_1 = dev_load_smem_ext(s_gp, 1U);
                    p1_1 = dev_load_smem_ext(s_gp, 2U);
                } else {
                    any_nz = true;
                    q1_1 = dev_load_smem_ext(s_gp, 1U) - dev_load_smem_ext(s_gp, 0U) * sa + pa;
                    p1_1 = dev_load_smem_ext(s_gp, 2U) - sa;
                }
            }
            if (!any_nz) continue;

            const ExtField elo = eq_lo[lo];
            const ExtField scz = dev_load_smem_ext(s_gp, 4U);
            const ExtField v0 = (t0 * q1_0 + p1_0 * q0_0) - scz;
            dev_accum_smem_ext_slot_n<128U>(s_acc, 0U, tid, elo * v0);
            if constexpr (UseC2) {
                const ExtField c2 = (t1 - t0) * (q1_1 - q1_0) + (p1_1 - p1_0) * (q0_1 - q0_0);
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * c2);
            } else {
                const ExtField v1 = (t1 * q1_1 + p1_1 * q0_1) - scz;
                const ExtField v2 = (((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0) +
                                     ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0)) -
                                    scz;
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * v1);
                dev_accum_smem_ext_slot_n<128U>(s_acc, 2U, tid, elo * v2);
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            ExtField ak = dev_load_smem_ext_slot_n<128U>(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eh);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Depth-1 (k == ell - 2, leaf_depth == 1) Multi-Round Fold (S >= 1) directly from Fp (ZERO d_strip writes, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_d1_fold_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    size_t out_len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const __grid_constant__ UnitFpGammaPowers gp,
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

    for (size_t t = gid; t < out_len; t += stride) {
        const uint64_t base = static_cast<uint64_t>(t) << fold_bits;
#pragma unroll 1
        for (uint32_t side = 0U; side < 2U; ++side) {
            ExtField sa, pa;
            const bool any_nz =
                dev_fold_d1_child_unit_fp(col0, base + (side == 0U ? 0ULL : half_k), hk2, m, s_w, sa, pa);
            ExtField* dst_p = (side == 0U) ? p0_out : p1_out;
            ExtField* dst_q = (side == 0U) ? q0_out : q1_out;
            if (!any_nz) {
                dst_p[t] = gp.two_g1;
                dst_q[t] = gp.g2;
            } else {
                dst_p[t] = gp.two_g1 - sa;
                dst_q[t] = gp.g2 - gp.g1 * sa + pa;
            }
        }
    }
}

__device__ __forceinline__ bool dev_load_d2_poly4_fp(const GpuLogUpColDev& col0,
                                                     uint64_t row,
                                                     uint64_t half_k,
                                                     Fp& a3,
                                                     Fp& a2,
                                                     Fp& a1,
                                                     Fp& a0) {
    Fp v0, v1, v2, v3;
    if (!dev_load_d2_quad_unit_fp(col0, row, half_k, v0, v1, v2, v3)) {
        a3 = Fp::zero();
        a2 = Fp::zero();
        a1 = Fp::zero();
        a0 = Fp::zero();
        return false;
    }
    const Fp p1 = -(v0 + v1);
    const Fp p0 = v0 * v1;
    const Fp q1 = -(v2 + v3);
    const Fp q0 = v2 * v3;
    a3 = p1 + q1;
    a2 = p0 + q0 + p1 * q1;
    a1 = p0 * q1 + p1 * q0;
    a0 = p0 * q0;
    return true;
}

__device__ __forceinline__ void dev_mul_monic_poly4_fp(Fp a3, Fp a2, Fp a1, Fp a0,
                                                       Fp b3, Fp b2, Fp b1, Fp b0,
                                                       Fp& c7, Fp& c6, Fp& c5, Fp& c4,
                                                       Fp& c3, Fp& c2, Fp& c1, Fp& c0) {
    c7 = a3 + b3;
    c6 = a2 + b2 + a3 * b3;
    c5 = a1 + b1 + a3 * b2 + a2 * b3;
    c4 = a0 + b0 + a3 * b1 + a2 * b2 + a1 * b3;
    c3 = a3 * b0 + a2 * b1 + a1 * b2 + a0 * b3;
    c2 = a2 * b0 + a1 * b1 + a0 * b2;
    c1 = a1 * b0 + a0 * b1;
    c0 = a0 * b0;
}

// MONIC PURE-Fp ZERO-ExtMul Depth-2 (k == ell - 3, leaf_depth == 2) Round 0 Evaluator (0 B spills!).
//   Q_X(g) = g^8 + sum_{m=0}^7 c_m(X)*g^m, P_X(g) = Q_X'(g)
//   F(X) - c_zero = sum_{m=0}^7 K_m * c_m(X), K_m = m*g^{m-1} + lam*g^m, c7(2) = 2*c7(1) - c7(0).
//   Inner loop: ZERO Ext*Ext muls (23 Ext*Fp slots in 34.5 KiB SMEM @ blockDim.x=64) + eq_hi factored out!
__global__ __launch_bounds__(64, 2) void logup_gkr_d2_eval_r0_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_k[8U * 3U];
    __shared__ uint64_t s_acc[23U * 3U * 64U];
    __shared__ uint64_t s_p4[16U * 64U];
    __shared__ uint64_t s_wred[2U * 3U];
    __shared__ uint64_t s_tot[3U * 3U];
    __shared__ uint64_t s_ep[4U * 3U];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;

    if (tid == 0U) {
        const ExtField g5 = gp.g4 * gp.g1;
        const ExtField g6 = gp.g4 * gp.g2;
        const ExtField g7 = gp.g4 * gp.g3;
        dev_store_smem_ext(s_k, 0U, lambda_k);
        ExtField k1 = lambda_k * gp.g1;
        k1.c0 += Fp::one();
        dev_store_smem_ext(s_k, 1U, k1);
        dev_store_smem_ext(s_k, 2U, gp.two_g1 + lambda_k * gp.g2);
        dev_store_smem_ext(s_k, 3U, gp.g2 * Fp::from_raw_unchecked(3ULL) + lambda_k * gp.g3);
        dev_store_smem_ext(s_k, 4U, gp.four_g3 + lambda_k * gp.g4);
        dev_store_smem_ext(s_k, 5U, gp.g4 * Fp::from_raw_unchecked(5ULL) + lambda_k * g5);
        dev_store_smem_ext(s_k, 6U, g5 * Fp::from_raw_unchecked(6ULL) + lambda_k * g6);
        dev_store_smem_ext(s_k, 7U, g6 * Fp::from_raw_unchecked(7ULL) + lambda_k * g7);
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        if (eq_hi[hi].is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < 69U; ++s) {
            s_acc[(s << 6U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t r0 = static_cast<uint64_t>(2ULL * idx);

            uint32_t nz_mask = 0U;
#pragma unroll 1
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint64_t row = r0 + ((s & 1U) ? 1ULL : 0ULL) + ((s >= 2U) ? half_k : 0ULL);
                Fp p3, p2, p1, p0;
                if (dev_load_d2_poly4_fp(col0, row, half_k, p3, p2, p1, p0)) {
                    nz_mask |= (1U << s);
                }
                const uint32_t off = s << 2U;
                s_p4[((off + 0U) << 6U) + tid] = p0.v;
                s_p4[((off + 1U) << 6U) + tid] = p1.v;
                s_p4[((off + 2U) << 6U) + tid] = p2.v;
                s_p4[((off + 3U) << 6U) + tid] = p3.v;
            }
            if (nz_mask == 0U) continue;

            const ExtField elo = eq_lo[lo];
#pragma unroll 1
            for (uint32_t xp = 0U; xp < 3U; ++xp) {
                Fp u0, u1, u2, u3, v0, v1, v2, v3;
                if (xp < 2U) {
                    const uint32_t uo = xp << 2U;
                    const uint32_t vo = (xp + 2U) << 2U;
                    u0 = Fp::from_raw_unchecked(s_p4[((uo + 0U) << 6U) + tid]);
                    u1 = Fp::from_raw_unchecked(s_p4[((uo + 1U) << 6U) + tid]);
                    u2 = Fp::from_raw_unchecked(s_p4[((uo + 2U) << 6U) + tid]);
                    u3 = Fp::from_raw_unchecked(s_p4[((uo + 3U) << 6U) + tid]);
                    v0 = Fp::from_raw_unchecked(s_p4[((vo + 0U) << 6U) + tid]);
                    v1 = Fp::from_raw_unchecked(s_p4[((vo + 1U) << 6U) + tid]);
                    v2 = Fp::from_raw_unchecked(s_p4[((vo + 2U) << 6U) + tid]);
                    v3 = Fp::from_raw_unchecked(s_p4[((vo + 3U) << 6U) + tid]);
                } else {
                    const Fp a10 = Fp::from_raw_unchecked(s_p4[(4U << 6U) + tid]);
                    const Fp a11 = Fp::from_raw_unchecked(s_p4[(5U << 6U) + tid]);
                    const Fp a12 = Fp::from_raw_unchecked(s_p4[(6U << 6U) + tid]);
                    const Fp a13 = Fp::from_raw_unchecked(s_p4[(7U << 6U) + tid]);
                    u0 = (a10 + a10) - Fp::from_raw_unchecked(s_p4[(0U << 6U) + tid]);
                    u1 = (a11 + a11) - Fp::from_raw_unchecked(s_p4[(1U << 6U) + tid]);
                    u2 = (a12 + a12) - Fp::from_raw_unchecked(s_p4[(2U << 6U) + tid]);
                    u3 = (a13 + a13) - Fp::from_raw_unchecked(s_p4[(3U << 6U) + tid]);
                    const Fp b10 = Fp::from_raw_unchecked(s_p4[(12U << 6U) + tid]);
                    const Fp b11 = Fp::from_raw_unchecked(s_p4[(13U << 6U) + tid]);
                    const Fp b12 = Fp::from_raw_unchecked(s_p4[(14U << 6U) + tid]);
                    const Fp b13 = Fp::from_raw_unchecked(s_p4[(15U << 6U) + tid]);
                    v0 = (b10 + b10) - Fp::from_raw_unchecked(s_p4[(8U << 6U) + tid]);
                    v1 = (b11 + b11) - Fp::from_raw_unchecked(s_p4[(9U << 6U) + tid]);
                    v2 = (b12 + b12) - Fp::from_raw_unchecked(s_p4[(10U << 6U) + tid]);
                    v3 = (b13 + b13) - Fp::from_raw_unchecked(s_p4[(11U << 6U) + tid]);
                }
                Fp c7, c6, c5, c4, c3, c2, c1, c0;
                dev_mul_monic_poly4_fp(u3, u2, u1, u0, v3, v2, v1, v0, c7, c6, c5, c4, c3, c2, c1, c0);
                if (xp < 2U) {
                    const uint32_t sb = xp * 8U;
                    if (c7.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 0U, tid, elo * c7);
                    if (c6.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 1U, tid, elo * c6);
                    if (c5.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 2U, tid, elo * c5);
                    if (c4.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 3U, tid, elo * c4);
                    if (c3.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 4U, tid, elo * c3);
                    if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 5U, tid, elo * c2);
                    if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 6U, tid, elo * c1);
                    if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, sb + 7U, tid, elo * c0);
                } else {
                    if (c6.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 16U, tid, elo * c6);
                    if (c5.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 17U, tid, elo * c5);
                    if (c4.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 18U, tid, elo * c4);
                    if (c3.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 19U, tid, elo * c3);
                    if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 20U, tid, elo * c2);
                    if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 21U, tid, elo * c1);
                    if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<64U>(s_acc, 22U, tid, elo * c0);
                }
            }
        }

        if (tid < 12U) s_ep[tid] = 0ULL;
        __syncthreads();
#pragma unroll 1
        for (uint32_t slot = 0U; slot < 23U; ++slot) {
            ExtField ak = dev_load_smem_ext_slot_n<64U>(s_acc, slot, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (tid == 0U) {
                const ExtField sk = dev_load_smem_ext(s_wred, 0U) + dev_load_smem_ext(s_wred, 1U);
                if (slot < 8U) {
                    const uint32_t m = 7U - slot;
                    if (slot == 0U) dev_store_smem_ext(s_ep, 3U, sk);
                    dev_store_smem_ext(s_ep, 0U, dev_load_smem_ext(s_ep, 0U) + sk * dev_load_smem_ext(s_k, m));
                } else if (slot < 16U) {
                    const uint32_t m = 15U - slot;
                    const ExtField km = dev_load_smem_ext(s_k, m);
                    dev_store_smem_ext(s_ep, 1U, dev_load_smem_ext(s_ep, 1U) + sk * km);
                    if (slot == 8U) {
                        const ExtField c7_0 = dev_load_smem_ext(s_ep, 3U);
                        dev_store_smem_ext(s_ep, 2U, dev_load_smem_ext(s_ep, 2U) + ((sk + sk) - c7_0) * km);
                    }
                } else {
                    const uint32_t m = 22U - slot;
                    dev_store_smem_ext(s_ep, 2U, dev_load_smem_ext(s_ep, 2U) + sk * dev_load_smem_ext(s_k, m));
                }
            }
            __syncthreads();
        }
        if (tid == 0U) {
            const ExtField eh = eq_hi[hi];
            dev_store_smem_ext(s_tot, 0U, dev_load_smem_ext(s_tot, 0U) + dev_load_smem_ext(s_ep, 0U) * eh);
            dev_store_smem_ext(s_tot, 1U, dev_load_smem_ext(s_tot, 1U) + dev_load_smem_ext(s_ep, 1U) * eh);
            dev_store_smem_ext(s_tot, 2U, dev_load_smem_ext(s_tot, 2U) + dev_load_smem_ext(s_ep, 2U) * eh);
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = dev_load_smem_ext(s_tot, 2U);
    }
}

__device__ __forceinline__ bool dev_fold_d2_child_unit_fp(const GpuLogUpColDev& col0,
                                                          uint64_t base_r,
                                                          uint64_t half_k,
                                                          uint32_t m,
                                                          const uint64_t* s_w,
                                                          const UnitFpGammaPowers& gp,
                                                          const ExtField& three_g2,
                                                          ExtField& p_out,
                                                          ExtField& q_out) {
    ExtField sc3 = ExtField::zero();
    ExtField sc2 = ExtField::zero();
    ExtField sc1 = ExtField::zero();
    ExtField sc0 = ExtField::zero();
    bool any_nz = false;
#pragma unroll 1
    for (uint32_t j = 0U; j < m; ++j) {
        Fp c3, c2, c1, c0;
        if (!dev_load_d2_poly4_fp(col0, base_r + j, half_k, c3, c2, c1, c0)) continue;
        any_nz = true;
        const ExtField ew = dev_load_smem_ext(s_w, j);
        if (c3.v != 0ULL) sc3 += ew * c3;
        if (c2.v != 0ULL) sc2 += ew * c2;
        if (c1.v != 0ULL) sc1 += ew * c1;
        if (c0.v != 0ULL) sc0 += ew * c0;
    }
    if (!any_nz) {
        p_out = gp.four_g3;
        q_out = gp.g4;
        return false;
    }
    q_out = gp.g4 + gp.g3 * sc3 + gp.g2 * sc2 + gp.g1 * sc1 + sc0;
    p_out = gp.four_g3 + three_g2 * sc3 + gp.two_g1 * sc2 + sc1;
    return true;
}

// FUSED Depth-2 (k == ell - 3, leaf_depth == 2) Multi-Round (r >= 1) Evaluator (eq_hi-factored + UseC2, 0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(128, 2) void logup_gkr_d2_fold_eval_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField c_zero,
    ExtField* __restrict__ block_out) {
    constexpr unsigned kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_w[64 * 3];
    __shared__ uint64_t s_c[4 * 3];
    __shared__ uint64_t s_acc[kSlots * 3U * 128U];
    __shared__ uint64_t s_wred[4 * 3];
    __shared__ uint64_t s_tot[3 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid < m) {
        dev_store_smem_ext(s_w, tid, d_w[tid]);
    }
    if (tid == 0U) {
        dev_store_smem_ext(s_c, 0U, lambda_k);
        dev_store_smem_ext(s_c, 1U, c_zero);
        dev_store_smem_ext(s_c, 2U, lambda_k * gp.g4 + gp.four_g3);
        dev_store_smem_ext(s_c, 3U, gp.g2 * Fp::from_raw_unchecked(3ULL));
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < kSlots * 3U; ++s) {
            s_acc[(s << 7U) + tid] = 0ULL;
        }

        const ExtField three_g2 = dev_load_smem_ext(s_c, 3U);
        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
            const uint64_t base1 = base0 + static_cast<uint64_t>(m);

            bool any_nz = false;
            ExtField q0_0, t0;
            {
                ExtField p0;
                if (!dev_fold_d2_child_unit_fp(col0, base0, half_k, m, s_w, gp, three_g2, p0, q0_0)) {
                    t0 = dev_load_smem_ext(s_c, 2U);
                } else {
                    any_nz = true;
                    t0 = dev_load_smem_ext(s_c, 0U) * q0_0 + p0;
                }
            }
            ExtField q0_1, t1;
            {
                ExtField p0;
                if (!dev_fold_d2_child_unit_fp(col0, base1, half_k, m, s_w, gp, three_g2, p0, q0_1)) {
                    t1 = dev_load_smem_ext(s_c, 2U);
                } else {
                    any_nz = true;
                    t1 = dev_load_smem_ext(s_c, 0U) * q0_1 + p0;
                }
            }
            ExtField q1_0, p1_0;
            if (dev_fold_d2_child_unit_fp(col0, base0 + half_k, half_k, m, s_w, gp, three_g2, p1_0, q1_0)) {
                any_nz = true;
            }
            ExtField q1_1, p1_1;
            if (dev_fold_d2_child_unit_fp(col0, base1 + half_k, half_k, m, s_w, gp, three_g2, p1_1, q1_1)) {
                any_nz = true;
            }
            if (!any_nz) continue;

            const ExtField elo = eq_lo[lo];
            const ExtField scz = dev_load_smem_ext(s_c, 1U);
            dev_accum_smem_ext_slot_n<128U>(s_acc, 0U, tid, elo * ((t0 * q1_0 + p1_0 * q0_0) - scz));
            if constexpr (UseC2) {
                const ExtField c2 = (t1 - t0) * (q1_1 - q1_0) + (p1_1 - p1_0) * (q0_1 - q0_0);
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * c2);
            } else {
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * ((t1 * q1_1 + p1_1 * q0_1) - scz));
                dev_accum_smem_ext_slot_n<128U>(
                    s_acc, 2U, tid,
                    elo * ((((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0) +
                            ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0)) -
                           scz));
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            ExtField ak = dev_load_smem_ext_slot_n<128U>(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eh);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Depth-2 (k == ell - 3, leaf_depth == 2) Multi-Round Fold (S >= 1) directly from Fp (ZERO d_strip writes, 0 B spills!).
__global__ __launch_bounds__(256) void logup_gkr_d2_fold_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    size_t out_len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const __grid_constant__ UnitFpGammaPowers gp,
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

    const ExtField three_g2 = gp.g2 * Fp::from_raw_unchecked(3ULL);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t t = gid; t < out_len; t += stride) {
        const uint64_t base = static_cast<uint64_t>(t) << fold_bits;
        ExtField p0, q0, p1, q1;
        (void)dev_fold_d2_child_unit_fp(col0, base, half_k, m, s_w, gp, three_g2, p0, q0);
        p0_out[t] = p0;
        q0_out[t] = q0;
        (void)dev_fold_d2_child_unit_fp(col0, base + half_k, half_k, m, s_w, gp, three_g2, p1, q1);
        p1_out[t] = p1;
        q1_out[t] = q1;
    }
}

// ============================================================================
// FUSED Depth-3 (k == ell - 4, leaf_depth == 3) Zero-Strip Unit-Fp Kernels (0 B Spills!)
// ============================================================================

__device__ __forceinline__ bool dev_load_d3_poly8_fp(const GpuLogUpColDev& col0,
                                                     uint64_t r,
                                                     uint64_t half_k,
                                                     Fp& c7, Fp& c6, Fp& c5, Fp& c4,
                                                     Fp& c3, Fp& c2, Fp& c1, Fp& c0) {
    const uint64_t hk2 = 2ULL * half_k;
    const Fp v0 = dev_eval_logup_col_fp(col0, r, 0ULL);
    const Fp v1 = dev_eval_logup_col_fp(col0, r + hk2, 0ULL);
    const Fp v2 = dev_eval_logup_col_fp(col0, r + 4ULL * half_k, 0ULL);
    const Fp v3 = dev_eval_logup_col_fp(col0, r + 6ULL * half_k, 0ULL);
    Fp v4, v5, v6, v7;
    if (col0.is_fast_msb_pair != 0U) {
        if ((v0.v | v1.v | v2.v | v3.v) == 0ULL) return false;
        const Fp sc = col0.pair_scale;
        v4 = v0 * sc;
        v5 = v1 * sc;
        v6 = v2 * sc;
        v7 = v3 * sc;
    } else {
        v4 = dev_eval_logup_col_fp(col0, r + 8ULL * half_k, 0ULL);
        v5 = dev_eval_logup_col_fp(col0, r + 10ULL * half_k, 0ULL);
        v6 = dev_eval_logup_col_fp(col0, r + 12ULL * half_k, 0ULL);
        v7 = dev_eval_logup_col_fp(col0, r + 14ULL * half_k, 0ULL);
        if ((v0.v | v1.v | v2.v | v3.v | v4.v | v5.v | v6.v | v7.v) == 0ULL) return false;
    }
    const Fp p1a = -(v0 + v1), p0a = v0 * v1;
    const Fp q1a = -(v2 + v3), q0a = v2 * v3;
    const Fp a3 = p1a + q1a;
    const Fp a2 = p0a + q0a + p1a * q1a;
    const Fp a1 = p0a * q1a + p1a * q0a;
    const Fp a0 = p0a * q0a;

    const Fp p1b = -(v4 + v5), p0b = v4 * v5;
    const Fp q1b = -(v6 + v7), q0b = v6 * v7;
    const Fp b3 = p1b + q1b;
    const Fp b2 = p0b + q0b + p1b * q1b;
    const Fp b1 = p0b * q1b + p1b * q0b;
    const Fp b0 = p0b * q0b;

    dev_mul_monic_poly4_fp(a3, a2, a1, a0, b3, b2, b1, b0, c7, c6, c5, c4, c3, c2, c1, c0);
    return true;
}

__device__ __forceinline__ void dev_init_d3_gpow_smem(const UnitFpGammaPowers& gp, uint64_t* s_g) {
    // s_g[0..8] = g^0..g^8 (g^0 = 1 unused; store g^1..g^8 at indices 1..8, 8*g^7 at index 0)
    const ExtField g5 = gp.g4 * gp.g1;
    const ExtField g6 = gp.g4 * gp.g2;
    const ExtField g7 = gp.g4 * gp.g3;
    const ExtField g8 = gp.g4 * gp.g4;
    dev_store_smem_ext(s_g, 0U, g7 * Fp::from_raw_unchecked(8ULL));
    dev_store_smem_ext(s_g, 1U, gp.g1);
    dev_store_smem_ext(s_g, 2U, gp.g2);
    dev_store_smem_ext(s_g, 3U, gp.g3);
    dev_store_smem_ext(s_g, 4U, gp.g4);
    dev_store_smem_ext(s_g, 5U, g5);
    dev_store_smem_ext(s_g, 6U, g6);
    dev_store_smem_ext(s_g, 7U, g7);
    dev_store_smem_ext(s_g, 8U, g8);
}

__device__ __forceinline__ bool dev_fold_d3_child_unit_fp_128(const GpuLogUpColDev& col0,
                                                              uint64_t base_r,
                                                              uint64_t half_k,
                                                              uint32_t m,
                                                              const uint64_t* s_w,
                                                              const uint64_t* s_g,
                                                              uint64_t* s_sc,
                                                              unsigned tid,
                                                              ExtField& p_out,
                                                              ExtField& q_out) {
    bool any_nz = false;
#pragma unroll
    for (unsigned s = 0U; s < 24U; ++s) {
        s_sc[(s << 7U) + tid] = 0ULL;
    }
#pragma unroll 1
    for (uint32_t j = 0U; j < m; ++j) {
        Fp c7, c6, c5, c4, c3, c2, c1, c0;
        if (!dev_load_d3_poly8_fp(col0, base_r + j, half_k, c7, c6, c5, c4, c3, c2, c1, c0)) continue;
        any_nz = true;
        const ExtField ew = dev_load_smem_ext(s_w, j);
        if (c7.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 7U, tid, ew * c7);
        if (c6.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 6U, tid, ew * c6);
        if (c5.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 5U, tid, ew * c5);
        if (c4.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 4U, tid, ew * c4);
        if (c3.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 3U, tid, ew * c3);
        if (c2.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 2U, tid, ew * c2);
        if (c1.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 1U, tid, ew * c1);
        if (c0.v != 0ULL) dev_accum_smem_ext_slot_n<128U>(s_sc, 0U, tid, ew * c0);
    }
    if (!any_nz) {
        p_out = dev_load_smem_ext(s_g, 0U);
        q_out = dev_load_smem_ext(s_g, 8U);
        return false;
    }
    ExtField q = dev_load_smem_ext(s_g, 8U) + dev_load_smem_ext_slot_n<128U>(s_sc, 0U, tid);
    ExtField p = dev_load_smem_ext(s_g, 0U) + dev_load_smem_ext_slot_n<128U>(s_sc, 1U, tid);
#pragma unroll 1
    for (uint32_t k = 1U; k <= 7U; ++k) {
        const ExtField sc = dev_load_smem_ext_slot_n<128U>(s_sc, k, tid);
        q += dev_load_smem_ext(s_g, k) * sc;
        if (k >= 2U) {
            p += (dev_load_smem_ext(s_g, k - 1U) * Fp::from_raw_unchecked(static_cast<uint64_t>(k))) * sc;
        }
    }
    p_out = p;
    q_out = q;
    return true;
}

// FUSED Depth-3 (k == ell - 4, leaf_depth == 3) Round 0 Evaluator (ZERO d_strip writes, eq_hi-factored, 0 B spills!).
__global__ __launch_bounds__(128, 2) void logup_gkr_d3_eval_r0_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField c_zero,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_g[9U * 3U];
    __shared__ uint64_t s_c[3U * 3U];
    __shared__ uint64_t s_acc[3U * 3U * 128U];
    __shared__ uint64_t s_tmp[4U * 3U * 128U];
    __shared__ uint64_t s_wred[4U * 3U];
    __shared__ uint64_t s_tot[3U * 3U];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid == 0U) {
        dev_init_d3_gpow_smem(gp, s_g);
        dev_store_smem_ext(s_c, 0U, lambda_k);
        dev_store_smem_ext(s_c, 1U, c_zero);
        dev_store_smem_ext(s_c, 2U, lambda_k * dev_load_smem_ext(s_g, 8U) + dev_load_smem_ext(s_g, 0U));
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < 9U; ++s) {
            s_acc[(s << 7U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t r0 = static_cast<uint64_t>(2ULL * idx);

            ExtField q1_0 = ExtField::zero(), p1_0 = ExtField::zero();
            ExtField q1_1 = ExtField::zero(), p1_1 = ExtField::zero();
            uint32_t nz_mask = 0U;
#pragma unroll 1
            for (uint32_t slot = 0U; slot < 4U; ++slot) {
                const uint64_t row = r0 + ((slot & 1U) ? 1ULL : 0ULL) + ((slot >= 2U) ? half_k : 0ULL);
                Fp c7, c6, c5, c4, c3, c2, c1, c0;
                if (!dev_load_d3_poly8_fp(col0, row, half_k, c7, c6, c5, c4, c3, c2, c1, c0)) continue;
                nz_mask |= (1U << slot);
                ExtField q = dev_load_smem_ext(s_g, 8U) +
                             dev_load_smem_ext(s_g, 7U) * c7 + dev_load_smem_ext(s_g, 6U) * c6 +
                             dev_load_smem_ext(s_g, 5U) * c5 + dev_load_smem_ext(s_g, 4U) * c4 +
                             dev_load_smem_ext(s_g, 3U) * c3 + dev_load_smem_ext(s_g, 2U) * c2 +
                             dev_load_smem_ext(s_g, 1U) * c1;
                q.c0 += c0;
                ExtField p = dev_load_smem_ext(s_g, 0U) +
                             dev_load_smem_ext(s_g, 6U) * (c7 * Fp::from_raw_unchecked(7ULL)) +
                             dev_load_smem_ext(s_g, 5U) * (c6 * Fp::from_raw_unchecked(6ULL)) +
                             dev_load_smem_ext(s_g, 4U) * (c5 * Fp::from_raw_unchecked(5ULL)) +
                             dev_load_smem_ext(s_g, 3U) * (c4 * Fp::from_raw_unchecked(4ULL)) +
                             dev_load_smem_ext(s_g, 2U) * (c3 * Fp::from_raw_unchecked(3ULL)) +
                             dev_load_smem_ext(s_g, 1U) * (c2 + c2);
                p.c0 += c1;
                if (slot < 2U) {
                    const uint32_t bs = slot << 1U;
                    dev_store_smem_ext_slot_n<128U>(s_tmp, bs, tid, q);
                    dev_store_smem_ext_slot_n<128U>(s_tmp, bs + 1U, tid, dev_load_smem_ext(s_c, 0U) * q + p);
                } else if (slot == 2U) {
                    q1_0 = q;
                    p1_0 = p;
                } else {
                    q1_1 = q;
                    p1_1 = p;
                }
            }
            if (nz_mask == 0U) continue;
            if ((nz_mask & 4U) == 0U) {
                q1_0 = dev_load_smem_ext(s_g, 8U);
                p1_0 = dev_load_smem_ext(s_g, 0U);
            }
            if ((nz_mask & 8U) == 0U) {
                q1_1 = dev_load_smem_ext(s_g, 8U);
                p1_1 = dev_load_smem_ext(s_g, 0U);
            }

            const ExtField elo = eq_lo[lo];
            const ExtField scz = dev_load_smem_ext(s_c, 1U);
            const ExtField q0_0 = (nz_mask & 1U) ? dev_load_smem_ext_slot_n<128U>(s_tmp, 0U, tid) : dev_load_smem_ext(s_g, 8U);
            const ExtField t0 = (nz_mask & 1U) ? dev_load_smem_ext_slot_n<128U>(s_tmp, 1U, tid) : dev_load_smem_ext(s_c, 2U);
            dev_accum_smem_ext_slot_n<128U>(s_acc, 0U, tid, elo * ((t0 * q1_0 + p1_0 * q0_0) - scz));

            const ExtField q0_1 = (nz_mask & 2U) ? dev_load_smem_ext_slot_n<128U>(s_tmp, 2U, tid) : dev_load_smem_ext(s_g, 8U);
            const ExtField t1 = (nz_mask & 2U) ? dev_load_smem_ext_slot_n<128U>(s_tmp, 3U, tid) : dev_load_smem_ext(s_c, 2U);
            dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * ((t1 * q1_1 + p1_1 * q0_1) - scz));

            dev_accum_smem_ext_slot_n<128U>(
                s_acc, 2U, tid,
                elo * ((((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0) +
                        ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0)) -
                       scz));
        }

#pragma unroll
        for (uint32_t k = 0U; k < 3U; ++k) {
            ExtField ak = dev_load_smem_ext_slot_n<128U>(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eh);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Depth-3 (k == ell - 4, leaf_depth == 3) Multi-Round (r >= 1) Evaluator (eq_hi-factored + UseC2, 0 B spills!).
template <bool UseC2>
__global__ __launch_bounds__(128, 2) void logup_gkr_d3_fold_eval_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint32_t log2_n_lo,
    uint32_t log2_chunks,
    size_t chunk_len,
    size_t num_tasks,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField lambda_k,
    ExtField c_zero,
    ExtField* __restrict__ block_out) {
    constexpr unsigned kSlots = UseC2 ? 2U : 3U;
    __shared__ uint64_t s_w[64U * 3U];
    __shared__ uint64_t s_g[9U * 3U];
    __shared__ uint64_t s_c[3U * 3U];
    __shared__ uint64_t s_sc[8U * 3U * 128U];
    __shared__ uint64_t s_acc[kSlots * 3U * 128U];
    __shared__ uint64_t s_wred[4U * 3U];
    __shared__ uint64_t s_tot[3U * 3U];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const uint32_t m = 1U << fold_bits;
    const size_t chunk_mask = (size_t(1) << log2_chunks) - 1ULL;
    if (tid < m) dev_store_smem_ext(s_w, tid, d_w[tid]);
    if (tid == 0U) {
        dev_init_d3_gpow_smem(gp, s_g);
        dev_store_smem_ext(s_c, 0U, lambda_k);
        dev_store_smem_ext(s_c, 1U, c_zero);
        dev_store_smem_ext(s_c, 2U, lambda_k * dev_load_smem_ext(s_g, 8U) + dev_load_smem_ext(s_g, 0U));
        dev_store_smem_ext(s_tot, 0U, ExtField::zero());
        dev_store_smem_ext(s_tot, 1U, ExtField::zero());
        dev_store_smem_ext(s_tot, 2U, ExtField::zero());
    }
    __syncthreads();

    for (size_t task = static_cast<size_t>(blockIdx.x); task < num_tasks;
         task += static_cast<size_t>(gridDim.x)) {
        const size_t hi = task >> log2_chunks;
        const ExtField eh = eq_hi[hi];
        if (eh.is_zero()) continue;

        const size_t lo_beg = (task & chunk_mask) * chunk_len;
        const size_t lo_end = lo_beg + chunk_len;
        const size_t hi_base = hi << log2_n_lo;

#pragma unroll
        for (unsigned s = 0U; s < kSlots * 3U; ++s) {
            s_acc[(s << 7U) + tid] = 0ULL;
        }

        for (size_t lo = lo_beg + tid; lo < lo_end; lo += blockDim.x) {
            const size_t idx = hi_base | lo;
            const uint64_t base0 = static_cast<uint64_t>(2ULL * idx) << fold_bits;
            const uint64_t base1 = base0 + static_cast<uint64_t>(m);

            bool any_nz = false;
            ExtField q0_0, t0;
            {
                ExtField p0;
                if (!dev_fold_d3_child_unit_fp_128(col0, base0, half_k, m, s_w, s_g, s_sc, tid, p0, q0_0)) {
                    t0 = dev_load_smem_ext(s_c, 2U);
                } else {
                    any_nz = true;
                    t0 = dev_load_smem_ext(s_c, 0U) * q0_0 + p0;
                }
            }
            ExtField q0_1, t1;
            {
                ExtField p0;
                if (!dev_fold_d3_child_unit_fp_128(col0, base1, half_k, m, s_w, s_g, s_sc, tid, p0, q0_1)) {
                    t1 = dev_load_smem_ext(s_c, 2U);
                } else {
                    any_nz = true;
                    t1 = dev_load_smem_ext(s_c, 0U) * q0_1 + p0;
                }
            }
            ExtField q1_0, p1_0;
            if (dev_fold_d3_child_unit_fp_128(col0, base0 + half_k, half_k, m, s_w, s_g, s_sc, tid, p1_0, q1_0)) {
                any_nz = true;
            }
            ExtField q1_1, p1_1;
            if (dev_fold_d3_child_unit_fp_128(col0, base1 + half_k, half_k, m, s_w, s_g, s_sc, tid, p1_1, q1_1)) {
                any_nz = true;
            }
            if (!any_nz) continue;

            const ExtField elo = eq_lo[lo];
            const ExtField scz = dev_load_smem_ext(s_c, 1U);
            dev_accum_smem_ext_slot_n<128U>(s_acc, 0U, tid, elo * ((t0 * q1_0 + p1_0 * q0_0) - scz));
            if constexpr (UseC2) {
                const ExtField c2 = (t1 - t0) * (q1_1 - q1_0) + (p1_1 - p1_0) * (q0_1 - q0_0);
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * c2);
            } else {
                dev_accum_smem_ext_slot_n<128U>(s_acc, 1U, tid, elo * ((t1 * q1_1 + p1_1 * q0_1) - scz));
                dev_accum_smem_ext_slot_n<128U>(
                    s_acc, 2U, tid,
                    elo * ((((t1 + t1) - t0) * ((q1_1 + q1_1) - q1_0) +
                            ((p1_1 + p1_1) - p1_0) * ((q0_1 + q0_1) - q0_0)) -
                           scz));
            }
        }

#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            ExtField ak = dev_load_smem_ext_slot_n<128U>(s_acc, k, tid);
            ak = dev_warp_reduce_ext(ak);
            if (lane == 0U) dev_store_smem_ext(s_wred, warp, ak);
            __syncthreads();
            if (warp == 0U) {
                ExtField bk = (lane < 4U) ? dev_load_smem_ext(s_wred, lane) : ExtField::zero();
                bk = dev_warp_reduce_ext(bk);
                if (lane == 0U) {
                    dev_store_smem_ext(s_tot, k, dev_load_smem_ext(s_tot, k) + bk * eh);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = dev_load_smem_ext(s_tot, 0U);
        block_out[3 * blockIdx.x + 1] = dev_load_smem_ext(s_tot, 1U);
        block_out[3 * blockIdx.x + 2] = UseC2 ? ExtField::zero() : dev_load_smem_ext(s_tot, 2U);
    }
}

// FUSED Depth-3 (k == ell - 4, leaf_depth == 3) Multi-Round Fold (S >= 1) directly from Fp (0 B spills!).
__global__ __launch_bounds__(128, 2) void logup_gkr_d3_fold_multi_unit_fp_kernel(
    const __grid_constant__ GpuLogUpColDev col0,
    uint64_t half_k,
    size_t out_len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_w,
    const __grid_constant__ UnitFpGammaPowers gp,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    __shared__ uint64_t s_w[64U * 3U];
    __shared__ uint64_t s_g[9U * 3U];
    __shared__ uint64_t s_sc[8U * 3U * 128U];
    const unsigned tid = threadIdx.x;
    const uint32_t m = 1U << fold_bits;
    if (tid < m) dev_store_smem_ext(s_w, tid, d_w[tid]);
    if (tid == 0U) dev_init_d3_gpow_smem(gp, s_g);
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < out_len; t += stride) {
        const uint64_t base = static_cast<uint64_t>(t) << fold_bits;
        ExtField p0, q0, p1, q1;
        (void)dev_fold_d3_child_unit_fp_128(col0, base, half_k, m, s_w, s_g, s_sc, tid, p0, q0);
        p0_out[t] = p0;
        q0_out[t] = q0;
        (void)dev_fold_d3_child_unit_fp_128(col0, base + half_k, half_k, m, s_w, s_g, s_sc, tid, p1, q1);
        p1_out[t] = p1;
        q1_out[t] = q1;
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
    const size_t slot = (stream == ctx.copy_stream) ? 1ULL : 0ULL;
    ScopedCompactPadGuard pad_guard(ctx, slot);
    auto& scratch = ctx.compact_pad[slot];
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
            case Codec::U32: resident.mode = 4U; break;
            case Codec::I32_MOD_P: resident.mode = 5U; break;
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
                dev.fp_ptr = compact_ptr;
                dev.valid_len = valid_fp_elems;
            } else {
                dev.fp_ptr = cached_fp_ptr;
                dev.ext_ptr = cached_ext_ptr;
                dev.valid_len = host_src.is_fp ? valid_fp_elems
                                               : static_cast<uint64_t>(host_src.ext_data.size());
            }
            if (host_src.is_fp && host_src.scale == Fp::one() && host_src.shift == Fp::zero()) {
                if (host_src.has_msb_pair == 0U && dev.desc.n_runs == 255U) {
                    dev.is_fast_identity = 1U;
                } else if (host_src.has_msb_pair == 1U && host_src.pair_shift == Fp::zero() &&
                           ell >= 1U && host_src.bit_dep_mask == (dev.half_mask - 1ULL)) {
                    dev.is_fast_msb_pair = 1U;
                }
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
            if (host_src.is_fp && host_src.scale == Fp::one() && host_src.shift == Fp::zero()) {
                if (host_src.has_msb_pair == 0U && dev.desc.n_runs == 255U) {
                    dev.is_fast_identity = 1U;
                } else if (host_src.has_msb_pair == 1U && host_src.pair_shift == Fp::zero() &&
                           ell >= 1U && host_src.bit_dep_mask == (dev.half_mask - 1ULL)) {
                    dev.is_fast_msb_pair = 1U;
                }
            }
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
        if (d0.v == 0ULL && d1.v == 0ULL) continue;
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

        ExtField d0 = ExtField::zero();
        ExtField d1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx0, chunk_start + idx0);
                if (dv.v != 0ULL) d0 += ew * dv;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx1, chunk_start + idx1);
                if (dv.v != 0ULL) d1 += ew * dv;
            }
        }
        if (d0.is_zero() && d1.is_zero()) continue;

        uint32_t seg_hint0 = dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base0));
        uint32_t seg_hint1 =
            (base1 < len) ? dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base1)) : num_segs;
        ExtField w0 = ExtField::zero();
        ExtField w1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const ExtField wv = dev_eval_jagged_w_hint(
                    chunk_start + static_cast<uint64_t>(idx0), seg_hint0, segs, num_segs, seg_terms, terms, eq_slab);
                if (!wv.is_zero()) w0 += ew * wv;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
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
// When UseC2 == true, computes only (f0, c2) with 2 ExtMuls/pair instead of 3 (host recovers f1, f2 from cur_claim).
template <bool UseC2>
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
        const ExtField nd0 = dev_ext_eq(d0, d1) ? d0 : (d0 + gamma * (d1 - d0));
        const ExtField nw0 = dev_ext_eq(w0, w1) ? w0 : (w0 + gamma * (w1 - w0));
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
            nd1 = dev_ext_eq(d2, d3) ? d2 : (d2 + gamma * (d3 - d2));
            nw1 = dev_ext_eq(w2, w3) ? w2 : (w2 + gamma * (w3 - w2));
            d_out[q1] = nd1;
            w_out[q1] = nw1;
        }

        const bool d0_z = nd0.is_zero();
        const bool w0_z = nw0.is_zero();
        if (!d0_z && !w0_z) acc0 += nd0 * nw0;
        if constexpr (UseC2) {
            const ExtField dd = nd1 - nd0;
            const ExtField dw = nw1 - nw0;
            if (!dd.is_zero() && !dw.is_zero()) {
                acc2 += dd * dw;
            }
        } else {
            const bool d1_z = nd1.is_zero();
            const bool w1_z = nw1.is_zero();
            if (!d1_z && !w1_z) acc1 += nd1 * nw1;
            if (!(d0_z && d1_z) && !(w0_z && w1_z)) {
                const ExtField nd2 = (nd1 + nd1) - nd0;
                const ExtField nw2 = (nw1 + nw1) - nw0;
                acc2 += nd2 * nw2;
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    if constexpr (!UseC2) acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        if constexpr (!UseC2) dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b2 = dev_warp_reduce_ext(b2);
        ExtField b1 = ExtField::zero();
        if constexpr (!UseC2) {
            b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b1 = dev_warp_reduce_ext(b1);
        }
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

template <bool UseC2>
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
        const bool d0_z = d0.is_zero();
        const bool d1_z = d1.is_zero();
        if (d0_z && d1_z) continue;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const bool w0_z = w0.is_zero();
        const bool w1_z = w1.is_zero();
        if (w0_z && w1_z) continue;
        if (!d0_z && !w0_z) acc0 += d0 * w0;
        if constexpr (UseC2) {
            const ExtField dd = d1 - d0;
            const ExtField dw = w1 - w0;
            if (!dd.is_zero() && !dw.is_zero()) {
                acc2 += dd * dw;
            }
        } else {
            if (!d1_z && !w1_z) acc1 += d1 * w1;
            const ExtField d2 = (d1 + d1) - d0;
            const ExtField w2 = (w1 + w1) - w0;
            acc2 += d2 * w2;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    if constexpr (!UseC2) acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        if constexpr (!UseC2) dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b2 = dev_warp_reduce_ext(b2);
        ExtField b1 = ExtField::zero();
        if constexpr (!UseC2) {
            b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
            b1 = dev_warp_reduce_ext(b1);
        }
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
        d_out[i] = dev_ext_eq(d0, d1) ? d0 : (d0 + gamma * (d1 - d0));
    }
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        w_out[i] = dev_ext_eq(w0, w1) ? w0 : (w0 + gamma * (w1 - w0));
    }
}

// ============================================================================
// Hopper sm_90a INT8 IMMA Byte-Plane Jagged SumCheck & Fold Kernels (0 B Spills)
// ============================================================================

constexpr uint32_t kJaggedImmaMaxTilePairs = 1024U;  // max |int32| = 33.4M, max |int64| = 1.45e17 << INT64_MAX

struct GpuJaggedImmaJob {
    const uint8_t* seg_bytes = nullptr;
    uint64_t row_stride_elems = 0ULL;
    uint64_t eq_lo_off = 0ULL;
    uint64_t eq_hi_off = 0ULL;
    uint64_t tile_prefix = 0ULL;
    uint32_t num_hi_rows = 0U;
    uint32_t num_m_tiles = 0U;
    uint32_t k_tile_pairs = 0U;
    uint32_t num_k_tiles = 0U;
};

struct GpuJaggedPairRange {
    size_t beg = 0ULL;
    size_t end = 0ULL;
    size_t prefix = 0ULL;
};

struct GpuJaggedFoldEqTask {
    uint64_t eq_lo_src_off = 0ULL;
    uint64_t eq_dst_off = 0ULL;
    uint64_t prefix = 0ULL;
    uint32_t num_items = 0U;
};

struct GpuJaggedImmaFoldDJob {
    const uint8_t* seg_bytes = nullptr;
    uint64_t out_q_offset = 0ULL;
    uint64_t tile_prefix = 0ULL;
    uint32_t num_q = 0U;
    uint32_t num_m_tiles = 0U;
};

struct GpuJaggedFoldW1DJob {
    uint64_t out_q_beg = 0ULL;
    uint64_t term_q_beg = 0ULL;
    uint64_t eq_hi_off = 0ULL;
    uint64_t eq_lo_folded_off = 0ULL;
    uint64_t lo_mask_folded = 0ULL;
    uint64_t prefix = 0ULL;
    uint32_t count = 0U;
    uint32_t m_lo_folded = 0U;
};

__device__ __forceinline__ size_t dev_map_pair_range(
    const GpuJaggedPairRange* __restrict__ ranges,
    uint32_t num_ranges,
    size_t idx) {
    uint32_t lo = 0U;
    uint32_t hi = num_ranges - 1U;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
        if (ranges[mid].prefix <= idx) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    return ranges[lo].beg + (idx - ranges[lo].prefix);
}

// Centered signed-byte decomposition: returns 8 signed bytes d_0..d_7 in [-128, 127]
// such that sum_{b=0}^{7} d_b * 2^(8*b) == x (mod P) for every canonical x in [0, P).
__device__ __forceinline__ uint64_t fp_to_signed_bytes_iop(uint64_t x) {
    constexpr uint64_t kMost = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t kHalf = 0x8080808080808080ULL;
    const uint64_t w = (x > kMost) ? (x + GOLDILOCKS_EPS) : x;
    return (w + kHalf) ^ kHalf;
}

__device__ __forceinline__ void pack_4u64_to_8planes_iop(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    uint32_t& p4, uint32_t& p5, uint32_t& p6, uint32_t& p7) {
    const uint32_t l0 = static_cast<uint32_t>(s0);
    const uint32_t l1 = static_cast<uint32_t>(s1);
    const uint32_t l2 = static_cast<uint32_t>(s2);
    const uint32_t l3 = static_cast<uint32_t>(s3);
    const uint32_t t01_01 = __byte_perm(l0, l1, 0x5140U);
    const uint32_t t23_01 = __byte_perm(l2, l3, 0x5140U);
    p0 = __byte_perm(t01_01, t23_01, 0x5410U);
    p1 = __byte_perm(t01_01, t23_01, 0x7632U);
    const uint32_t t01_23 = __byte_perm(l0, l1, 0x7362U);
    const uint32_t t23_23 = __byte_perm(l2, l3, 0x7362U);
    p2 = __byte_perm(t01_23, t23_23, 0x5410U);
    p3 = __byte_perm(t01_23, t23_23, 0x7632U);

    const uint32_t h0 = static_cast<uint32_t>(s0 >> 32);
    const uint32_t h1 = static_cast<uint32_t>(s1 >> 32);
    const uint32_t h2 = static_cast<uint32_t>(s2 >> 32);
    const uint32_t h3 = static_cast<uint32_t>(s3 >> 32);
    const uint32_t u01_01 = __byte_perm(h0, h1, 0x5140U);
    const uint32_t u23_01 = __byte_perm(h2, h3, 0x5140U);
    p4 = __byte_perm(u01_01, u23_01, 0x5410U);
    p5 = __byte_perm(u01_01, u23_01, 0x7632U);
    const uint32_t u01_23 = __byte_perm(h0, h1, 0x7362U);
    const uint32_t u23_23 = __byte_perm(h2, h3, 0x7362U);
    p6 = __byte_perm(u01_23, u23_23, 0x5410U);
    p7 = __byte_perm(u01_23, u23_23, 0x7632U);
}

__device__ __forceinline__ void pack_4u32_to_4planes_iop(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    const uint32_t t01_01 = __byte_perm(w0, w1, 0x5140U);
    const uint32_t t23_01 = __byte_perm(w2, w3, 0x5140U);
    p0 = __byte_perm(t01_01, t23_01, 0x5410U);
    p1 = __byte_perm(t01_01, t23_01, 0x7632U);
    const uint32_t t01_23 = __byte_perm(w0, w1, 0x7362U);
    const uint32_t t23_23 = __byte_perm(w2, w3, 0x7362U);
    p2 = __byte_perm(t01_23, t23_23, 0x5410U);
    p3 = __byte_perm(t01_23, t23_23, 0x7632U);
}

__device__ __forceinline__ void pack_4u16_to_2planes_iop(
    uint32_t u0, uint32_t u1, uint32_t& p0, uint32_t& p1) {
    p0 = __byte_perm(u0, u1, 0x6420U);
    p1 = __byte_perm(u0, u1, 0x7531U);
}

__device__ __forceinline__ uint32_t dev_load_u32_safe_iop(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

__device__ __forceinline__ void dev_load_u32x2_safe_iop(
    const uint8_t* p, uint32_t& w0, uint32_t& w1) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        w0 = v.x;
        w1 = v.y;
    } else {
        w0 = dev_load_u32_safe_iop(p);
        w1 = dev_load_u32_safe_iop(p + 4);
    }
}

__device__ __forceinline__ void dev_load_u32x4_safe_iop(
    const uint8_t* p, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    if ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        w0 = v.x;
        w1 = v.y;
        w2 = v.z;
        w3 = v.w;
    } else {
        w0 = dev_load_u32_safe_iop(p);
        w1 = dev_load_u32_safe_iop(p + 4);
        w2 = dev_load_u32_safe_iop(p + 8);
        w3 = dev_load_u32_safe_iop(p + 12);
    }
}

__device__ __forceinline__ uint64_t dev_ext_comp_iop(const ExtField& e, uint32_t comp) {
    return (comp == 0U) ? e.c0.v : ((comp == 1U) ? e.c1.v : e.c2.v);
}

__device__ __forceinline__ Fp dev_signed64_to_fp_iop(int64_t v) {
    if (v >= 0LL) {
        return Fp::from_raw_unchecked(static_cast<uint64_t>(v));
    }
    return Fp::from_raw_unchecked(GOLDILOCKS_P - static_cast<uint64_t>(-v));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_acc_m16n8k32_u8_s8_iop(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_s8_s8_iop(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Hopper IMMA.16832 byte-plane evaluator for narrow compact segments (U8/U16/U32/I32_MOD_P)
// across Round 0 and all streamed Jagged SumCheck rounds r >= 0.
// Wave 2: reads pre-packed L2-resident eq_packed (2 coalesced 128B warp loads/kt; 0 sB staging,
// 0 fp_to_signed_bytes_iop / pack_4u64_to_8planes_iop inside hot loop, skipped on zero tiles!).
// CodecTag: 0=U8 (1 plane u8), 1=U16 (2 planes u8), 2=U32 (4 planes u8), 3=I32_MOD_P (3 u8 + 1 s8).
template <int CodecTag>
__global__ __launch_bounds__(192) void jagged_imma_eval_r_kernel(
    const GpuJaggedImmaJob* __restrict__ jobs,
    uint32_t num_jobs,
    uint64_t total_tiles,
    uint32_t round_r,
    const uint32_t* __restrict__ eq_packed,
    const ExtField* __restrict__ eq_hi_slab,
    ExtField* __restrict__ block_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kNumPlanes = (CodecTag == 0) ? 1 : ((CodecTag == 1) ? 2 : 4);
    [[maybe_unused]] constexpr int kP1 = (kNumPlanes >= 2) ? 1 : 0;
    [[maybe_unused]] constexpr int kP2 = (kNumPlanes >= 4) ? 2 : 0;
    [[maybe_unused]] constexpr int kP3 = (kNumPlanes >= 4) ? 3 : 0;
    [[maybe_unused]] constexpr bool kTopSigned = (CodecTag == 3);
    constexpr size_t kWidth = (CodecTag == 0) ? 1ULL : ((CodecTag == 1) ? 2ULL : 4ULL);

    __shared__ uint32_t sA[kNumPlanes][16][9];
    __shared__ uint64_t sRes[6][8][2];
    __shared__ uint64_t sAcc[3][8 * 3];
    __shared__ uint32_t s_a_nz[2];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;

    if (tid < 24U) {
        sAcc[0][tid] = 0ULL;
        sAcc[1][tid] = 0ULL;
        sAcc[2][tid] = 0ULL;
    }
    if (tid < 2U) {
        s_a_nz[tid] = 0U;
    }
    __syncthreads();

    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < total_tiles;
         tile += static_cast<uint64_t>(gridDim.x)) {
        uint32_t lo = 0U;
        uint32_t hi = num_jobs - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (jobs[mid].tile_prefix <= tile) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedImmaJob job = jobs[lo];
        const uint64_t local_tile = tile - job.tile_prefix;
        const uint32_t m_tile = static_cast<uint32_t>(local_tile / job.num_k_tiles);
        const uint32_t k_tile = static_cast<uint32_t>(local_tile - static_cast<uint64_t>(m_tile) * job.num_k_tiles);
        const uint32_t h_base = m_tile * 8U;
        const uint64_t k_base = static_cast<uint64_t>(k_tile) * job.k_tile_pairs;
        const uint32_t num_kt = job.k_tile_pairs >> 5U;

        // Fast zero-eq_hi tile skip: if all 8 hi-rows in this tile have eq_hi == 0, skip ALL HBM3 reads & MMA!
        if (tid < 8U) {
            const uint32_t h_local = h_base + tid;
            if (h_local < job.num_hi_rows && !eq_hi_slab[job.eq_hi_off + h_local].is_zero()) {
                atomicOr(&s_a_nz[1], 1U);
            }
        }
        __syncthreads();
        const uint32_t tile_eq_nz = s_a_nz[1];
        __syncthreads();
        if (tile_eq_nz == 0U) continue;

        int32_t d0[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d1[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d2[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d3[4] = {0, 0, 0, 0};
        bool tile_any_nz = false;

        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            const uint64_t k0 = k_base + static_cast<uint64_t>(kt) * 32ULL;
            const uint32_t cur_slot = kt & 1U;
            const uint32_t nxt_slot = cur_slot ^ 1U;

            if (tid < 64U) {
                const uint32_t load_r = tid >> 3U;
                const uint32_t load_kg = tid & 7U;
                const uint32_t h_local = h_base + load_r;
                uint32_t pe0 = 0U;
                [[maybe_unused]] uint32_t pe1 = 0U, pe2 = 0U, pe3 = 0U;
                uint32_t po0 = 0U;
                [[maybe_unused]] uint32_t po1 = 0U, po2 = 0U, po3 = 0U;
                if (h_local < job.num_hi_rows) {
                    const uint8_t* row_ptr =
                        job.seg_bytes + static_cast<size_t>(h_local) * static_cast<size_t>(job.row_stride_elems) * kWidth;
                    const uint64_t y0 = k0 + static_cast<uint64_t>(load_kg) * 4ULL;
                    if (round_r == 0U) {
                        const uint8_t* p = row_ptr + static_cast<size_t>(2ULL * y0) * kWidth;
                        if constexpr (CodecTag == 0) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pe0 = __byte_perm(u0, u1, 0x6420U);
                            po0 = __byte_perm(u0, u1, 0x7531U);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t v0, v1, v2, v3;
                            dev_load_u32x4_safe_iop(p, v0, v1, v2, v3);
                            const uint32_t e01 = __byte_perm(v0, v1, 0x5410U);
                            const uint32_t e23 = __byte_perm(v2, v3, 0x5410U);
                            pack_4u16_to_2planes_iop(e01, e23, pe0, pe1);
                            const uint32_t o01 = __byte_perm(v0, v1, 0x7632U);
                            const uint32_t o23 = __byte_perm(v2, v3, 0x7632U);
                            pack_4u16_to_2planes_iop(o01, o23, po0, po1);
                        } else {
                            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                            dev_load_u32x4_safe_iop(p, a0, a1, a2, a3);
                            dev_load_u32x4_safe_iop(p + 16, b0, b1, b2, b3);
                            pack_4u32_to_4planes_iop(a0, a2, b0, b2, pe0, pe1, pe2, pe3);
                            pack_4u32_to_4planes_iop(a1, a3, b1, b3, po0, po1, po2, po3);
                        }
                    } else if (round_r == 1U) {
                        const uint8_t* p = row_ptr + static_cast<size_t>(2ULL * y0) * kWidth;
                        if constexpr (CodecTag == 0) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pe0 = __byte_perm(u0, u1, 0x5410U);
                            po0 = __byte_perm(u0, u1, 0x7632U);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t v0, v1, v2, v3;
                            dev_load_u32x4_safe_iop(p, v0, v1, v2, v3);
                            pack_4u16_to_2planes_iop(v0, v2, pe0, pe1);
                            pack_4u16_to_2planes_iop(v1, v3, po0, po1);
                        } else {
                            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                            dev_load_u32x4_safe_iop(p, a0, a1, a2, a3);
                            dev_load_u32x4_safe_iop(p + 16, b0, b1, b2, b3);
                            pack_4u32_to_4planes_iop(a0, a1, b0, b1, pe0, pe1, pe2, pe3);
                            pack_4u32_to_4planes_iop(a2, a3, b2, b3, po0, po1, po2, po3);
                        }
                    } else {
                        const uint64_t m = 1ULL << round_r;
                        const uint64_t elem_left = ((y0 >> round_r) << (round_r + 1U)) + (y0 & (m - 1ULL));
                        const uint64_t elem_right = elem_left + m;
                        const uint8_t* pl = row_ptr + static_cast<size_t>(elem_left) * kWidth;
                        const uint8_t* pr = row_ptr + static_cast<size_t>(elem_right) * kWidth;
                        if constexpr (CodecTag == 0) {
                            pe0 = dev_load_u32_safe_iop(pl);
                            po0 = dev_load_u32_safe_iop(pr);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(pl, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, pe0, pe1);
                            dev_load_u32x2_safe_iop(pr, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, po0, po1);
                        } else {
                            uint32_t w0, w1, w2, w3;
                            dev_load_u32x4_safe_iop(pl, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, pe0, pe1, pe2, pe3);
                            dev_load_u32x4_safe_iop(pr, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, po0, po1, po2, po3);
                        }
                    }
                }
                uint32_t nz = pe0 | po0;
                sA[0][load_r][load_kg] = pe0;
                sA[0][load_r + 8U][load_kg] = po0;
                if constexpr (kNumPlanes >= 2) {
                    nz |= pe1 | po1;
                    sA[kP1][load_r][load_kg] = pe1;
                    sA[kP1][load_r + 8U][load_kg] = po1;
                }
                if constexpr (kNumPlanes >= 4) {
                    nz |= pe2 | po2 | pe3 | po3;
                    sA[kP2][load_r][load_kg] = pe2;
                    sA[kP2][load_r + 8U][load_kg] = po2;
                    sA[kP3][load_r][load_kg] = pe3;
                    sA[kP3][load_r + 8U][load_kg] = po3;
                }
                if (__any_sync(0xFFFFFFFFU, nz != 0U) && (lane == 0U)) {
                    atomicOr(&s_a_nz[cur_slot], 1U);
                }
            } else if (tid == 64U) {
                s_a_nz[nxt_slot] = 0U;
            }
            __syncthreads();

            if (s_a_nz[cur_slot] != 0U) {
                tile_any_nz = true;
                const uint64_t blk_off = job.eq_lo_off + (k0 >> 5U);
                const uint32_t* bp = eq_packed + blk_off * 384ULL + static_cast<uint64_t>(warp_id) * 64ULL;
                const uint32_t b0 = bp[lane];
                const uint32_t b1 = bp[32U + lane];
                {
                    const uint32_t a0 = sA[0][g_id][t_grp];
                    const uint32_t a1 = sA[0][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[0][g_id][4U + t_grp];
                    const uint32_t a3 = sA[0][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0, b1);
                }
                if constexpr (kNumPlanes >= 2) {
                    const uint32_t a0 = sA[kP1][g_id][t_grp];
                    const uint32_t a1 = sA[kP1][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[kP1][g_id][4U + t_grp];
                    const uint32_t a3 = sA[kP1][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0, b1);
                }
                if constexpr (kNumPlanes >= 4) {
                    const uint32_t a0 = sA[kP2][g_id][t_grp];
                    const uint32_t a1 = sA[kP2][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[kP2][g_id][4U + t_grp];
                    const uint32_t a3 = sA[kP2][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d2[0], d2[1], d2[2], d2[3], a0, a1, a2, a3, b0, b1);

                    const uint32_t c0 = sA[kP3][g_id][t_grp];
                    const uint32_t c1 = sA[kP3][g_id + 8U][t_grp];
                    const uint32_t c2 = sA[kP3][g_id][4U + t_grp];
                    const uint32_t c3 = sA[kP3][g_id + 8U][4U + t_grp];
                    if constexpr (kTopSigned) {
                        mma_acc_m16n8k32_s8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
                    } else {
                        mma_acc_m16n8k32_u8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        if (!tile_any_nz) {
            if (tid < 2U) s_a_nz[tid] = 0U;
            __syncthreads();
            continue;
        }

        int64_t q_even = static_cast<int64_t>(d0[0]) + static_cast<int64_t>(d0[1]) * 256LL;
        int64_t q_odd = static_cast<int64_t>(d0[2]) + static_cast<int64_t>(d0[3]) * 256LL;
        if constexpr (kNumPlanes >= 2) {
            q_even += static_cast<int64_t>(d1[0]) * 256LL + static_cast<int64_t>(d1[1]) * 65536LL;
            q_odd += static_cast<int64_t>(d1[2]) * 256LL + static_cast<int64_t>(d1[3]) * 65536LL;
        }
        if constexpr (kNumPlanes >= 4) {
            q_even += static_cast<int64_t>(d2[0]) * 65536LL + static_cast<int64_t>(d2[1]) * 16777216LL +
                      static_cast<int64_t>(d3[0]) * 16777216LL + static_cast<int64_t>(d3[1]) * 4294967296LL;
            q_odd += static_cast<int64_t>(d2[2]) * 65536LL + static_cast<int64_t>(d2[3]) * 16777216LL +
                     static_cast<int64_t>(d3[2]) * 16777216LL + static_cast<int64_t>(d3[3]) * 4294967296LL;
        }

        Fp v_even = dev_signed64_to_fp_iop(q_even).mul_pow2_mod192(16U * t_grp);
        Fp v_odd = dev_signed64_to_fp_iop(q_odd).mul_pow2_mod192(16U * t_grp);
        v_even += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v_even.v, 1));
        v_even += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v_even.v, 2));
        v_odd += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v_odd.v, 1));
        v_odd += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v_odd.v, 2));

        if (t_grp == 0U) {
            sRes[warp_id][g_id][0] = v_even.v;
            sRes[warp_id][g_id][1] = v_odd.v;
        }
        __syncthreads();

        if (tid < 8U) {
            const uint32_t h_local = h_base + tid;
            if (h_local < job.num_hi_rows) {
                const ExtField eh = eq_hi_slab[job.eq_hi_off + h_local];
                if (!eh.is_zero()) {
                    const ExtField s00(Fp::from_raw_unchecked(sRes[0][tid][0]),
                                       Fp::from_raw_unchecked(sRes[1][tid][0]),
                                       Fp::from_raw_unchecked(sRes[2][tid][0]));
                    const ExtField s01(Fp::from_raw_unchecked(sRes[3][tid][0]),
                                       Fp::from_raw_unchecked(sRes[4][tid][0]),
                                       Fp::from_raw_unchecked(sRes[5][tid][0]));
                    const ExtField s10(Fp::from_raw_unchecked(sRes[0][tid][1]),
                                       Fp::from_raw_unchecked(sRes[1][tid][1]),
                                       Fp::from_raw_unchecked(sRes[2][tid][1]));
                    const ExtField s11(Fp::from_raw_unchecked(sRes[3][tid][1]),
                                       Fp::from_raw_unchecked(sRes[4][tid][1]),
                                       Fp::from_raw_unchecked(sRes[5][tid][1]));
                    const ExtField s11_2 = s11 + s11;
                    const ExtField cross = s01 + s10;
                    const ExtField t2 = (s00 + (s11_2 + s11_2)) - (cross + cross);
                    dev_store_smem_ext(sAcc[0], tid, dev_load_smem_ext(sAcc[0], tid) + eh * s00);
                    dev_store_smem_ext(sAcc[1], tid, dev_load_smem_ext(sAcc[1], tid) + eh * s11);
                    dev_store_smem_ext(sAcc[2], tid, dev_load_smem_ext(sAcc[2], tid) + eh * t2);
                }
            }
        }
        if (tid < 2U) s_a_nz[tid] = 0U;
        __syncthreads();
    }

    if (warp_id == 0U) {
        ExtField f0 = (lane < 8U) ? dev_load_smem_ext(sAcc[0], lane) : ExtField::zero();
        ExtField f1 = (lane < 8U) ? dev_load_smem_ext(sAcc[1], lane) : ExtField::zero();
        ExtField f2 = (lane < 8U) ? dev_load_smem_ext(sAcc[2], lane) : ExtField::zero();
        f0 = dev_warp_reduce_ext(f0);
        f1 = dev_warp_reduce_ext(f1);
        f2 = dev_warp_reduce_ext(f2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = f0;
            block_out[3U * blockIdx.x + 1U] = f1;
            block_out[3U * blockIdx.x + 2U] = f2;
        }
    }
#else
    (void)jobs; (void)num_jobs; (void)total_tiles; (void)round_r;
    (void)eq_packed; (void)eq_hi_slab; (void)block_out;
#endif
}

// Pre-pack eq_lo / eq_eff into warp-coalesced IMMA byte-planes once per round (r >= 0):
// Per 32-pair (64-ExtField) block: 6 coords * 64 u32 = 384 u32 = 1536 B (identical footprint to 64 ExtFields).
__global__ __launch_bounds__(256) void pack_jagged_imma_eval_eq_kernel(
    const GpuJaggedFoldEqTask* __restrict__ tasks,
    uint32_t num_tasks,
    uint64_t total_blks,
    const ExtField* __restrict__ eq_src,
    uint32_t* __restrict__ eq_packed_out) {
    const uint64_t total_work = total_blks * 48ULL;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = gid; w < total_work; w += stride) {
        const uint64_t blk_global = w / 48ULL;
        const uint32_t b_idx = static_cast<uint32_t>(w - blk_global * 48ULL);
        uint32_t lo = 0U;
        uint32_t hi = num_tasks - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (tasks[mid].prefix <= blk_global) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedFoldEqTask task = tasks[lo];
        const uint64_t blk_local = blk_global - task.prefix;
        const uint32_t coord_id = b_idx >> 3U;
        const uint32_t kg = b_idx & 7U;
        const uint64_t is_odd = (coord_id >= 3U) ? 1ULL : 0ULL;
        const uint32_t comp = (coord_id >= 3U) ? (coord_id - 3U) : coord_id;
        const ExtField* ep =
            eq_src + task.eq_lo_src_off + blk_local * 64ULL + static_cast<uint64_t>(kg) * 8ULL + is_odd;
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        pack_4u64_to_8planes_iop(
            fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[0], comp)),
            fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[2], comp)),
            fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[4], comp)),
            fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[6], comp)),
            p0, p1, p2, p3, p4, p5, p6, p7);
        uint32_t* out = eq_packed_out + (task.eq_dst_off + blk_local) * 384ULL +
                        static_cast<uint64_t>(coord_id) * 64ULL + ((kg >= 4U) ? 32ULL : 0ULL) + (kg & 3U);
        out[0] = p0;
        out[4] = p1;
        out[8] = p2;
        out[12] = p3;
        out[16] = p4;
        out[20] = p5;
        out[24] = p6;
        out[28] = p7;
    }
}

// Precompute effective eq_lo basis for IMMA streamed round r >= 1:
//   eq_eff[dst + 2*(k*m + j) + 0] = g[j] * sum_t g[t] * eq_lo[(2*k)*m + t]
//   eq_eff[dst + 2*(k*m + j) + 1] = g[j] * sum_t g[t] * eq_lo[(2*k+1)*m + t]
__global__ __launch_bounds__(256) void build_jagged_imma_eval_eq_kernel(
    const GpuJaggedFoldEqTask* __restrict__ tasks,
    uint32_t num_tasks,
    uint64_t total_items,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ eq_eff_out) {
    extern __shared__ uint64_t s_w[];
    const uint32_t m = 1U << fold_bits;
    for (uint32_t j = threadIdx.x; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_fold_w[j]);
    }
    __syncthreads();

    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = gid; idx < total_items; idx += stride) {
        uint32_t lo = 0U;
        uint32_t hi = num_tasks - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (tasks[mid].prefix <= idx) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedFoldEqTask task = tasks[lo];
        const uint64_t k = idx - task.prefix;
        const uint64_t base0 = (2ULL * k) << fold_bits;
        const uint64_t base1 = base0 + static_cast<uint64_t>(m);
        ExtField e0 = ExtField::zero();
        ExtField e1 = ExtField::zero();
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField g = dev_load_smem_ext(s_w, j);
            e0 += g * eq_slab[task.eq_lo_src_off + base0 + j];
            e1 += g * eq_slab[task.eq_lo_src_off + base1 + j];
        }
        const uint64_t y_base = k << fold_bits;
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField g = dev_load_smem_ext(s_w, j);
            const uint64_t y = y_base + j;
            eq_eff_out[task.eq_dst_off + 2ULL * y + 0ULL] = g * e0;
            eq_eff_out[task.eq_dst_off + 2ULL * y + 1ULL] = g * e1;
        }
    }
}

// Pre-fold eq_lo by d_fold_w (length 2^fold_bits) for fast 1-mul-per-q W materialization in fold_round(rs - 1).
__global__ __launch_bounds__(256) void build_jagged_fold_w_eq_kernel(
    const GpuJaggedFoldEqTask* __restrict__ tasks,
    uint32_t num_tasks,
    uint64_t total_items,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    const ExtField* __restrict__ eq_slab,
    ExtField* __restrict__ eq_folded_out) {
    extern __shared__ uint64_t s_w[];
    const uint32_t m = 1U << fold_bits;
    for (uint32_t j = threadIdx.x; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_fold_w[j]);
    }
    __syncthreads();

    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = gid; idx < total_items; idx += stride) {
        uint32_t lo = 0U;
        uint32_t hi = num_tasks - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (tasks[mid].prefix <= idx) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedFoldEqTask task = tasks[lo];
        const uint64_t q = idx - task.prefix;
        const uint64_t base = q << fold_bits;
        ExtField acc = ExtField::zero();
        for (uint32_t j = 0U; j < m; ++j) {
            acc += dev_load_smem_ext(s_w, j) * eq_slab[task.eq_lo_src_off + base + j];
        }
        eq_folded_out[task.eq_dst_off + q] = acc;
    }
}

// Hopper IMMA.16832 multi-round D folding kernel for 1 <= rs <= 5 (m = 2^rs in {2, 4, 8, 16, 32}):
// Hoists sB + (b0, b1) into registers ONCE before the tile loop (0 sB work per tile!), coalesced 16*m
// element loads, fast zero-tile skip, 1..4 mma.m16n8k32 per 16 outputs across U8/U16/U32/I32_MOD_P!
template <int CodecTag>
__global__ __launch_bounds__(96) void jagged_imma_fold_d_small_kernel(
    const GpuJaggedImmaFoldDJob* __restrict__ jobs,
    uint32_t num_jobs,
    uint64_t total_tiles,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    ExtField* __restrict__ d_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kNumPlanes = (CodecTag == 0) ? 1 : ((CodecTag == 1) ? 2 : 4);
    [[maybe_unused]] constexpr int kP1 = (kNumPlanes >= 2) ? 1 : 0;
    [[maybe_unused]] constexpr int kP2 = (kNumPlanes >= 4) ? 2 : 0;
    [[maybe_unused]] constexpr int kP3 = (kNumPlanes >= 4) ? 3 : 0;
    [[maybe_unused]] constexpr bool kTopSigned = (CodecTag == 3);
    constexpr size_t kWidth = (CodecTag == 0) ? 1ULL : ((CodecTag == 1) ? 2ULL : 4ULL);

    __shared__ uint32_t sA[kNumPlanes][16][9];
    __shared__ uint32_t sB[3][8][9];
    __shared__ uint64_t sRes[3][16];
    __shared__ uint32_t s_a_nz[2];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t m = 1U << fold_bits;
    const uint32_t num_kg = (m + 3U) >> 2U;

    // Pack d_fold_w[0..m-1] (zero-padded to 32) into sB ONCE and hoist (b0, b1) into registers!
    if (tid < 24U) {
        const uint32_t comp = tid >> 3U;
        const uint32_t kg = tid & 7U;
        const uint32_t j0 = kg * 4U;
        const uint64_t s0 = (j0 + 0U < m) ? fp_to_signed_bytes_iop(dev_ext_comp_iop(d_fold_w[j0 + 0U], comp)) : 0ULL;
        const uint64_t s1 = (j0 + 1U < m) ? fp_to_signed_bytes_iop(dev_ext_comp_iop(d_fold_w[j0 + 1U], comp)) : 0ULL;
        const uint64_t s2 = (j0 + 2U < m) ? fp_to_signed_bytes_iop(dev_ext_comp_iop(d_fold_w[j0 + 2U], comp)) : 0ULL;
        const uint64_t s3 = (j0 + 3U < m) ? fp_to_signed_bytes_iop(dev_ext_comp_iop(d_fold_w[j0 + 3U], comp)) : 0ULL;
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        pack_4u64_to_8planes_iop(s0, s1, s2, s3, p0, p1, p2, p3, p4, p5, p6, p7);
        sB[comp][0][kg] = p0;
        sB[comp][1][kg] = p1;
        sB[comp][2][kg] = p2;
        sB[comp][3][kg] = p3;
        sB[comp][4][kg] = p4;
        sB[comp][5][kg] = p5;
        sB[comp][6][kg] = p6;
        sB[comp][7][kg] = p7;
    }
    if (tid < 2U) {
        s_a_nz[tid] = 0U;
    }
    __syncthreads();

    const uint32_t b0 = sB[warp_id][g_id][t_grp];
    const uint32_t b1 = (fold_bits == 5U) ? sB[warp_id][g_id][4U + t_grp] : 0U;
    const bool active_kg = (t_grp < num_kg);

    uint32_t tile_iter = 0U;
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < total_tiles;
         tile += static_cast<uint64_t>(gridDim.x), ++tile_iter) {
        uint32_t lo = 0U;
        uint32_t hi = num_jobs - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (jobs[mid].tile_prefix <= tile) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedImmaFoldDJob job = jobs[lo];
        const uint32_t m_tile = static_cast<uint32_t>(tile - job.tile_prefix);
        const uint32_t q_base = m_tile * 16U;
        const uint32_t cur_slot = tile_iter & 1U;
        const uint32_t nxt_slot = cur_slot ^ 1U;

        if (tid < 64U) {
            uint32_t nz = 0U;
            if (fold_bits == 5U) {
                const uint32_t load_r0 = tid >> 3U;
                const uint32_t load_kg = tid & 7U;
                const uint32_t k_off = load_kg * 4U;
#pragma unroll
                for (uint32_t half = 0U; half < 2U; ++half) {
                    const uint32_t r_slot = load_r0 + half * 8U;
                    const uint32_t q_local = q_base + r_slot;
                    uint32_t p0 = 0U;
                    [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                    if (q_local < job.num_q) {
                        const uint8_t* p = job.seg_bytes + (static_cast<size_t>(q_local) * 32ULL + k_off) * kWidth;
                        if constexpr (CodecTag == 0) {
                            p0 = dev_load_u32_safe_iop(p);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, p0, p1);
                        } else {
                            uint32_t w0, w1, w2, w3;
                            dev_load_u32x4_safe_iop(p, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, p0, p1, p2, p3);
                        }
                    }
                    nz |= p0;
                    sA[0][r_slot][load_kg] = p0;
                    if constexpr (kNumPlanes >= 2) {
                        nz |= p1;
                        sA[kP1][r_slot][load_kg] = p1;
                    }
                    if constexpr (kNumPlanes >= 4) {
                        nz |= p2 | p3;
                        sA[kP2][r_slot][load_kg] = p2;
                        sA[kP3][r_slot][load_kg] = p3;
                    }
                }
            } else if (fold_bits == 4U) {
                const uint32_t r_slot = tid >> 2U;
                const uint32_t load_kg = tid & 3U;
                const uint32_t q_local = q_base + r_slot;
                uint32_t p0 = 0U;
                [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                if (q_local < job.num_q) {
                    const uint8_t* p = job.seg_bytes + (static_cast<size_t>(q_local) * 16ULL + load_kg * 4ULL) * kWidth;
                    if constexpr (CodecTag == 0) {
                        p0 = dev_load_u32_safe_iop(p);
                    } else if constexpr (CodecTag == 1) {
                        uint32_t u0, u1;
                        dev_load_u32x2_safe_iop(p, u0, u1);
                        pack_4u16_to_2planes_iop(u0, u1, p0, p1);
                    } else {
                        uint32_t w0, w1, w2, w3;
                        dev_load_u32x4_safe_iop(p, w0, w1, w2, w3);
                        pack_4u32_to_4planes_iop(w0, w1, w2, w3, p0, p1, p2, p3);
                    }
                }
                nz = p0;
                sA[0][r_slot][load_kg] = p0;
                if constexpr (kNumPlanes >= 2) {
                    nz |= p1;
                    sA[kP1][r_slot][load_kg] = p1;
                }
                if constexpr (kNumPlanes >= 4) {
                    nz |= p2 | p3;
                    sA[kP2][r_slot][load_kg] = p2;
                    sA[kP3][r_slot][load_kg] = p3;
                }
            } else if (fold_bits == 3U) {
                if (tid < 32U) {
                    const uint32_t r_slot = tid >> 1U;
                    const uint32_t load_kg = tid & 1U;
                    const uint32_t q_local = q_base + r_slot;
                    uint32_t p0 = 0U;
                    [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                    if (q_local < job.num_q) {
                        const uint8_t* p =
                            job.seg_bytes + (static_cast<size_t>(q_local) * 8ULL + load_kg * 4ULL) * kWidth;
                        if constexpr (CodecTag == 0) {
                            p0 = dev_load_u32_safe_iop(p);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, p0, p1);
                        } else {
                            uint32_t w0, w1, w2, w3;
                            dev_load_u32x4_safe_iop(p, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, p0, p1, p2, p3);
                        }
                    }
                    nz = p0;
                    sA[0][r_slot][load_kg] = p0;
                    if constexpr (kNumPlanes >= 2) {
                        nz |= p1;
                        sA[kP1][r_slot][load_kg] = p1;
                    }
                    if constexpr (kNumPlanes >= 4) {
                        nz |= p2 | p3;
                        sA[kP2][r_slot][load_kg] = p2;
                        sA[kP3][r_slot][load_kg] = p3;
                    }
                }
            } else if (fold_bits == 2U) {
                if (tid < 16U) {
                    const uint32_t r_slot = tid;
                    const uint32_t q_local = q_base + r_slot;
                    uint32_t p0 = 0U;
                    [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                    if (q_local < job.num_q) {
                        const uint8_t* p = job.seg_bytes + (static_cast<size_t>(q_local) * 4ULL) * kWidth;
                        if constexpr (CodecTag == 0) {
                            p0 = dev_load_u32_safe_iop(p);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, p0, p1);
                        } else {
                            uint32_t w0, w1, w2, w3;
                            dev_load_u32x4_safe_iop(p, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, p0, p1, p2, p3);
                        }
                    }
                    nz = p0;
                    sA[0][r_slot][0] = p0;
                    if constexpr (kNumPlanes >= 2) {
                        nz |= p1;
                        sA[kP1][r_slot][0] = p1;
                    }
                    if constexpr (kNumPlanes >= 4) {
                        nz |= p2 | p3;
                        sA[kP2][r_slot][0] = p2;
                        sA[kP3][r_slot][0] = p3;
                    }
                }
            } else {
                // fold_bits == 1U (m = 2): load 2 contiguous elements per output q into bytes 0..1 of kg = 0.
                if (tid < 16U) {
                    const uint32_t r_slot = tid;
                    const uint32_t q_local = q_base + r_slot;
                    uint32_t p0 = 0U;
                    [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                    if (q_local < job.num_q) {
                        const uint8_t* p = job.seg_bytes + (static_cast<size_t>(q_local) * 2ULL) * kWidth;
                        if constexpr (CodecTag == 0) {
                            p0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U);
                        } else if constexpr (CodecTag == 1) {
                            const uint32_t u0 = dev_load_u32_safe_iop(p);
                            pack_4u16_to_2planes_iop(u0, 0U, p0, p1);
                        } else {
                            uint32_t w0, w1;
                            dev_load_u32x2_safe_iop(p, w0, w1);
                            pack_4u32_to_4planes_iop(w0, w1, 0U, 0U, p0, p1, p2, p3);
                        }
                    }
                    nz = p0;
                    sA[0][r_slot][0] = p0;
                    if constexpr (kNumPlanes >= 2) {
                        nz |= p1;
                        sA[kP1][r_slot][0] = p1;
                    }
                    if constexpr (kNumPlanes >= 4) {
                        nz |= p2 | p3;
                        sA[kP2][r_slot][0] = p2;
                        sA[kP3][r_slot][0] = p3;
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFU, nz != 0U) && (lane == 0U)) {
                atomicOr(&s_a_nz[cur_slot], 1U);
            }
        } else if (tid == 64U) {
            s_a_nz[nxt_slot] = 0U;
        }
        __syncthreads();

        if (s_a_nz[cur_slot] == 0U) {
            __syncthreads();
            continue;
        }

        int32_t d0[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d1[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d2[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d3[4] = {0, 0, 0, 0};
        {
            const uint32_t a0 = active_kg ? sA[0][g_id][t_grp] : 0U;
            const uint32_t a1 = active_kg ? sA[0][g_id + 8U][t_grp] : 0U;
            const uint32_t a2 = (fold_bits == 5U) ? sA[0][g_id][4U + t_grp] : 0U;
            const uint32_t a3 = (fold_bits == 5U) ? sA[0][g_id + 8U][4U + t_grp] : 0U;
            mma_acc_m16n8k32_u8_s8_iop(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0, b1);
        }
        if constexpr (kNumPlanes >= 2) {
            const uint32_t a0 = active_kg ? sA[kP1][g_id][t_grp] : 0U;
            const uint32_t a1 = active_kg ? sA[kP1][g_id + 8U][t_grp] : 0U;
            const uint32_t a2 = (fold_bits == 5U) ? sA[kP1][g_id][4U + t_grp] : 0U;
            const uint32_t a3 = (fold_bits == 5U) ? sA[kP1][g_id + 8U][4U + t_grp] : 0U;
            mma_acc_m16n8k32_u8_s8_iop(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0, b1);
        }
        if constexpr (kNumPlanes >= 4) {
            const uint32_t a0 = active_kg ? sA[kP2][g_id][t_grp] : 0U;
            const uint32_t a1 = active_kg ? sA[kP2][g_id + 8U][t_grp] : 0U;
            const uint32_t a2 = (fold_bits == 5U) ? sA[kP2][g_id][4U + t_grp] : 0U;
            const uint32_t a3 = (fold_bits == 5U) ? sA[kP2][g_id + 8U][4U + t_grp] : 0U;
            mma_acc_m16n8k32_u8_s8_iop(d2[0], d2[1], d2[2], d2[3], a0, a1, a2, a3, b0, b1);

            const uint32_t c0 = active_kg ? sA[kP3][g_id][t_grp] : 0U;
            const uint32_t c1 = active_kg ? sA[kP3][g_id + 8U][t_grp] : 0U;
            const uint32_t c2 = (fold_bits == 5U) ? sA[kP3][g_id][4U + t_grp] : 0U;
            const uint32_t c3 = (fold_bits == 5U) ? sA[kP3][g_id + 8U][4U + t_grp] : 0U;
            if constexpr (kTopSigned) {
                mma_acc_m16n8k32_s8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
            } else {
                mma_acc_m16n8k32_u8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
            }
        }

        int64_t q_r0 = static_cast<int64_t>(d0[0]) + static_cast<int64_t>(d0[1]) * 256LL;
        int64_t q_r1 = static_cast<int64_t>(d0[2]) + static_cast<int64_t>(d0[3]) * 256LL;
        if constexpr (kNumPlanes >= 2) {
            q_r0 += static_cast<int64_t>(d1[0]) * 256LL + static_cast<int64_t>(d1[1]) * 65536LL;
            q_r1 += static_cast<int64_t>(d1[2]) * 256LL + static_cast<int64_t>(d1[3]) * 65536LL;
        }
        if constexpr (kNumPlanes >= 4) {
            q_r0 += static_cast<int64_t>(d2[0]) * 65536LL + static_cast<int64_t>(d2[1]) * 16777216LL +
                    static_cast<int64_t>(d3[0]) * 16777216LL + static_cast<int64_t>(d3[1]) * 4294967296LL;
            q_r1 += static_cast<int64_t>(d2[2]) * 65536LL + static_cast<int64_t>(d2[3]) * 16777216LL +
                    static_cast<int64_t>(d3[2]) * 16777216LL + static_cast<int64_t>(d3[3]) * 4294967296LL;
        }

        Fp v0 = dev_signed64_to_fp_iop(q_r0).mul_pow2_mod192(16U * t_grp);
        Fp v1 = dev_signed64_to_fp_iop(q_r1).mul_pow2_mod192(16U * t_grp);
        v0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v0.v, 1));
        v0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v0.v, 2));
        v1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v1.v, 1));
        v1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v1.v, 2));

        if (t_grp == 0U) {
            sRes[warp_id][g_id] = v0.v;
            sRes[warp_id][g_id + 8U] = v1.v;
        }
        __syncthreads();

        if (tid < 16U) {
            const uint32_t q_local = q_base + tid;
            if (q_local < job.num_q) {
                d_out[job.out_q_offset + q_local] = ExtField(
                    Fp::from_raw_unchecked(sRes[0][tid]),
                    Fp::from_raw_unchecked(sRes[1][tid]),
                    Fp::from_raw_unchecked(sRes[2][tid]));
            }
        }
        __syncthreads();
    }
#else
    (void)jobs; (void)num_jobs; (void)total_tiles; (void)fold_bits; (void)d_fold_w; (void)d_out;
#endif
}

// Hopper IMMA.16832 multi-round D folding kernel for rs >= 6 (m = 2^rs in {64, 128, 256, 512}):
// computes d_out[q] = sum_{j=0}^{m-1} D[q*m + j] * d_fold_w[j] across narrow compact segments.
template <int CodecTag>
__global__ __launch_bounds__(96) void jagged_imma_fold_d_kernel(
    const GpuJaggedImmaFoldDJob* __restrict__ jobs,
    uint32_t num_jobs,
    uint64_t total_tiles,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    ExtField* __restrict__ d_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kNumPlanes = (CodecTag == 0) ? 1 : ((CodecTag == 1) ? 2 : 4);
    [[maybe_unused]] constexpr int kP1 = (kNumPlanes >= 2) ? 1 : 0;
    [[maybe_unused]] constexpr int kP2 = (kNumPlanes >= 4) ? 2 : 0;
    [[maybe_unused]] constexpr int kP3 = (kNumPlanes >= 4) ? 3 : 0;
    [[maybe_unused]] constexpr bool kTopSigned = (CodecTag == 3);
    constexpr size_t kWidth = (CodecTag == 0) ? 1ULL : ((CodecTag == 1) ? 2ULL : 4ULL);

    __shared__ uint32_t sA[kNumPlanes][16][9];
    __shared__ uint32_t sB[3][8][9];
    __shared__ uint64_t sRes[3][16];
    __shared__ uint32_t s_a_nz[2];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t m = 1U << fold_bits;
    const uint32_t num_kt = m >> 5U;
    if (tid < 2U) {
        s_a_nz[tid] = 0U;
    }
    __syncthreads();

    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < total_tiles;
         tile += static_cast<uint64_t>(gridDim.x)) {
        uint32_t lo = 0U;
        uint32_t hi = num_jobs - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (jobs[mid].tile_prefix <= tile) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedImmaFoldDJob job = jobs[lo];
        const uint32_t m_tile = static_cast<uint32_t>(tile - job.tile_prefix);
        const uint32_t q_base = m_tile * 16U;

        int32_t d0[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d1[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d2[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t d3[4] = {0, 0, 0, 0};
        bool tile_any_nz = false;

        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            const uint32_t k0 = kt * 32U;
            const uint32_t cur_slot = kt & 1U;
            const uint32_t nxt_slot = cur_slot ^ 1U;
            if (tid < 64U) {
                const uint32_t load_r0 = tid >> 3U;
                const uint32_t load_kg = tid & 7U;
                const uint32_t k_off = k0 + load_kg * 4U;
                uint32_t nz = 0U;
#pragma unroll
                for (uint32_t half = 0U; half < 2U; ++half) {
                    const uint32_t r_slot = load_r0 + half * 8U;
                    const uint32_t q_local = q_base + r_slot;
                    uint32_t p0 = 0U;
                    [[maybe_unused]] uint32_t p1 = 0U, p2 = 0U, p3 = 0U;
                    if (q_local < job.num_q) {
                        const uint8_t* p =
                            job.seg_bytes + (static_cast<size_t>(q_local) * m + k_off) * kWidth;
                        if constexpr (CodecTag == 0) {
                            p0 = dev_load_u32_safe_iop(p);
                        } else if constexpr (CodecTag == 1) {
                            uint32_t u0, u1;
                            dev_load_u32x2_safe_iop(p, u0, u1);
                            pack_4u16_to_2planes_iop(u0, u1, p0, p1);
                        } else {
                            uint32_t w0, w1, w2, w3;
                            dev_load_u32x4_safe_iop(p, w0, w1, w2, w3);
                            pack_4u32_to_4planes_iop(w0, w1, w2, w3, p0, p1, p2, p3);
                        }
                    }
                    nz |= p0;
                    sA[0][r_slot][load_kg] = p0;
                    if constexpr (kNumPlanes >= 2) {
                        nz |= p1;
                        sA[kP1][r_slot][load_kg] = p1;
                    }
                    if constexpr (kNumPlanes >= 4) {
                        nz |= p2 | p3;
                        sA[kP2][r_slot][load_kg] = p2;
                        sA[kP3][r_slot][load_kg] = p3;
                    }
                }
                if (__any_sync(0xFFFFFFFFU, nz != 0U) && (lane == 0U)) {
                    atomicOr(&s_a_nz[cur_slot], 1U);
                }
            } else if (tid < 88U) {
                const uint32_t b_idx = tid - 64U;
                const uint32_t comp = b_idx >> 3U;
                const uint32_t kg = b_idx & 7U;
                const ExtField* ep = d_fold_w + k0 + kg * 4U;
                uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
                pack_4u64_to_8planes_iop(
                    fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[0], comp)),
                    fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[1], comp)),
                    fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[2], comp)),
                    fp_to_signed_bytes_iop(dev_ext_comp_iop(ep[3], comp)),
                    p0, p1, p2, p3, p4, p5, p6, p7);
                sB[comp][0][kg] = p0;
                sB[comp][1][kg] = p1;
                sB[comp][2][kg] = p2;
                sB[comp][3][kg] = p3;
                sB[comp][4][kg] = p4;
                sB[comp][5][kg] = p5;
                sB[comp][6][kg] = p6;
                sB[comp][7][kg] = p7;
            } else if (tid == 88U) {
                s_a_nz[nxt_slot] = 0U;
            }
            __syncthreads();

            if (s_a_nz[cur_slot] != 0U) {
                tile_any_nz = true;
                const uint32_t b0 = sB[warp_id][g_id][t_grp];
                const uint32_t b1 = sB[warp_id][g_id][4U + t_grp];
                {
                    const uint32_t a0 = sA[0][g_id][t_grp];
                    const uint32_t a1 = sA[0][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[0][g_id][4U + t_grp];
                    const uint32_t a3 = sA[0][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0, b1);
                }
                if constexpr (kNumPlanes >= 2) {
                    const uint32_t a0 = sA[kP1][g_id][t_grp];
                    const uint32_t a1 = sA[kP1][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[kP1][g_id][4U + t_grp];
                    const uint32_t a3 = sA[kP1][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0, b1);
                }
                if constexpr (kNumPlanes >= 4) {
                    const uint32_t a0 = sA[kP2][g_id][t_grp];
                    const uint32_t a1 = sA[kP2][g_id + 8U][t_grp];
                    const uint32_t a2 = sA[kP2][g_id][4U + t_grp];
                    const uint32_t a3 = sA[kP2][g_id + 8U][4U + t_grp];
                    mma_acc_m16n8k32_u8_s8_iop(d2[0], d2[1], d2[2], d2[3], a0, a1, a2, a3, b0, b1);

                    const uint32_t c0 = sA[kP3][g_id][t_grp];
                    const uint32_t c1 = sA[kP3][g_id + 8U][t_grp];
                    const uint32_t c2 = sA[kP3][g_id][4U + t_grp];
                    const uint32_t c3 = sA[kP3][g_id + 8U][4U + t_grp];
                    if constexpr (kTopSigned) {
                        mma_acc_m16n8k32_s8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
                    } else {
                        mma_acc_m16n8k32_u8_s8_iop(d3[0], d3[1], d3[2], d3[3], c0, c1, c2, c3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        if (!tile_any_nz) {
            if (tid < 2U) s_a_nz[tid] = 0U;
            __syncthreads();
            continue;
        }

        int64_t q_r0 = static_cast<int64_t>(d0[0]) + static_cast<int64_t>(d0[1]) * 256LL;
        int64_t q_r1 = static_cast<int64_t>(d0[2]) + static_cast<int64_t>(d0[3]) * 256LL;
        if constexpr (kNumPlanes >= 2) {
            q_r0 += static_cast<int64_t>(d1[0]) * 256LL + static_cast<int64_t>(d1[1]) * 65536LL;
            q_r1 += static_cast<int64_t>(d1[2]) * 256LL + static_cast<int64_t>(d1[3]) * 65536LL;
        }
        if constexpr (kNumPlanes >= 4) {
            q_r0 += static_cast<int64_t>(d2[0]) * 65536LL + static_cast<int64_t>(d2[1]) * 16777216LL +
                    static_cast<int64_t>(d3[0]) * 16777216LL + static_cast<int64_t>(d3[1]) * 4294967296LL;
            q_r1 += static_cast<int64_t>(d2[2]) * 65536LL + static_cast<int64_t>(d2[3]) * 16777216LL +
                    static_cast<int64_t>(d3[2]) * 16777216LL + static_cast<int64_t>(d3[3]) * 4294967296LL;
        }

        Fp v0 = dev_signed64_to_fp_iop(q_r0).mul_pow2_mod192(16U * t_grp);
        Fp v1 = dev_signed64_to_fp_iop(q_r1).mul_pow2_mod192(16U * t_grp);
        v0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v0.v, 1));
        v0 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v0.v, 2));
        v1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v1.v, 1));
        v1 += Fp::from_raw_unchecked(__shfl_xor_sync(0xFFFFFFFFU, v1.v, 2));

        if (t_grp == 0U) {
            sRes[warp_id][g_id] = v0.v;
            sRes[warp_id][g_id + 8U] = v1.v;
        }
        __syncthreads();

        if (tid < 16U) {
            const uint32_t q_local = q_base + tid;
            if (q_local < job.num_q) {
                d_out[job.out_q_offset + q_local] = ExtField(
                    Fp::from_raw_unchecked(sRes[0][tid]),
                    Fp::from_raw_unchecked(sRes[1][tid]),
                    Fp::from_raw_unchecked(sRes[2][tid]));
            }
        }
        if (tid < 2U) s_a_nz[tid] = 0U;
        __syncthreads();
    }
#else
    (void)jobs; (void)num_jobs; (void)total_tiles; (void)fold_bits; (void)d_fold_w; (void)d_out;
#endif
}

// Fast coalesced narrow compact D-folding kernel for 1 <= rs <= 4 (or non-IMMA) with zero-block skip!
// Eliminates scalar binary-search fallback on 8B/3B T=128 where select_plan chooses rs = 3..4!
template <int CodecTag>
__global__ __launch_bounds__(256) void jagged_fold_d_narrow_kernel(
    const GpuJaggedImmaFoldDJob* __restrict__ jobs,
    uint32_t num_jobs,
    uint64_t total_q,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    ExtField* __restrict__ d_out) {
    constexpr size_t kWidth = (CodecTag == 0) ? 1ULL : ((CodecTag == 1) ? 2ULL : 4ULL);
    extern __shared__ uint64_t s_w[];
    const uint32_t m = 1U << fold_bits;
    for (uint32_t j = threadIdx.x; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_fold_w[j]);
    }
    __syncthreads();

    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = gid; idx < total_q; idx += stride) {
        uint32_t lo = 0U;
        uint32_t hi = num_jobs - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (jobs[mid].tile_prefix <= idx) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedImmaFoldDJob job = jobs[lo];
        const uint64_t q_local = idx - job.tile_prefix;
        const uint8_t* p = job.seg_bytes + (static_cast<size_t>(q_local) << fold_bits) * kWidth;

        ExtField acc = ExtField::zero();
        bool any_nz = false;
        if constexpr (CodecTag == 0) {
            if (m >= 4U) {
#pragma unroll 1
                for (uint32_t j = 0U; j < m; j += 4U) {
                    const uint32_t w4 = dev_load_u32_safe_iop(p + j);
                    if (w4 == 0U) continue;
                    any_nz = true;
                    const uint32_t b0 = w4 & 0xFFU;
                    const uint32_t b1 = (w4 >> 8U) & 0xFFU;
                    const uint32_t b2 = (w4 >> 16U) & 0xFFU;
                    const uint32_t b3 = w4 >> 24U;
                    if (b0 != 0U) acc += dev_load_smem_ext(s_w, j + 0U) * Fp::from_raw_unchecked(b0);
                    if (b1 != 0U) acc += dev_load_smem_ext(s_w, j + 1U) * Fp::from_raw_unchecked(b1);
                    if (b2 != 0U) acc += dev_load_smem_ext(s_w, j + 2U) * Fp::from_raw_unchecked(b2);
                    if (b3 != 0U) acc += dev_load_smem_ext(s_w, j + 3U) * Fp::from_raw_unchecked(b3);
                }
            } else {
                const uint32_t b0 = p[0];
                const uint32_t b1 = p[1];
                if ((b0 | b1) != 0U) {
                    any_nz = true;
                    if (b0 != 0U) acc += dev_load_smem_ext(s_w, 0U) * Fp::from_raw_unchecked(b0);
                    if (b1 != 0U) acc += dev_load_smem_ext(s_w, 1U) * Fp::from_raw_unchecked(b1);
                }
            }
        } else if constexpr (CodecTag == 1) {
#pragma unroll 1
            for (uint32_t j = 0U; j < m; j += 2U) {
                const uint32_t w2 = dev_load_u32_safe_iop(p + 2ULL * j);
                if (w2 == 0U) continue;
                any_nz = true;
                const uint32_t u0 = w2 & 0xFFFFU;
                const uint32_t u1 = w2 >> 16U;
                if (u0 != 0U) acc += dev_load_smem_ext(s_w, j + 0U) * Fp::from_raw_unchecked(u0);
                if (u1 != 0U) acc += dev_load_smem_ext(s_w, j + 1U) * Fp::from_raw_unchecked(u1);
            }
        } else if constexpr (CodecTag == 2) {
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const uint32_t u = dev_load_u32_safe_iop(p + 4ULL * j);
                if (u != 0U) {
                    any_nz = true;
                    acc += dev_load_smem_ext(s_w, j) * Fp::from_raw_unchecked(u);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t j = 0U; j < m; ++j) {
                const uint32_t u = dev_load_u32_safe_iop(p + 4ULL * j);
                if (u != 0U) {
                    any_nz = true;
                    acc += dev_load_smem_ext(s_w, j) *
                           Fp::from_raw_unchecked(dev_jagged_signed_to_raw(static_cast<int32_t>(u)));
                }
            }
        }
        if (any_nz) {
            d_out[job.out_q_offset + q_local] = acc;
        }
    }
}

// Disjoint-wave pre-folded 1D W accumulator (1 ExtField mul per folded output q!).
// Wave 0 uses Overwrite = true (write-only, eliminates ~12 GiB unnecessary HBM3 reads on w_dst).
template <bool Overwrite>
__global__ __launch_bounds__(256) void jagged_fold_w_prefolded_1d_kernel(
    const GpuJaggedFoldW1DJob* __restrict__ jobs,
    uint32_t num_jobs,
    uint64_t total_q,
    const ExtField* __restrict__ eq_slab,
    const ExtField* __restrict__ eq_lo_folded,
    ExtField* __restrict__ w_out) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = gid; idx < total_q; idx += stride) {
        uint32_t lo = 0U;
        uint32_t hi = num_jobs - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) >> 1U);
            if (jobs[mid].prefix <= idx) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        const GpuJaggedFoldW1DJob job = jobs[lo];
        const uint64_t local_q = idx - job.prefix;
        const uint64_t q_term = job.term_q_beg + local_q;
        const ExtField eh = eq_slab[job.eq_hi_off + (q_term >> job.m_lo_folded)];
        if (!eh.is_zero()) {
            const ExtField val = eh * eq_lo_folded[job.eq_lo_folded_off + (q_term & job.lo_mask_folded)];
            if constexpr (Overwrite) {
                w_out[job.out_q_beg + local_q] = val;
            } else {
                w_out[job.out_q_beg + local_q] += val;
            }
        }
    }
}

// Exact scalar residual D-fold over uncovered q-ranges (FP64, PACKED_INT20, boundary q's).
__global__ __launch_bounds__(256) void jagged_sc_fold_d_scalar_ranges_kernel(
    GpuJaggedCompactInput input,
    uint64_t chunk_start,
    size_t len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    const GpuJaggedPairRange* __restrict__ q_ranges,
    uint32_t num_ranges,
    size_t total_q,
    ExtField* __restrict__ d_out) {
    extern __shared__ uint64_t s_w[];
    const uint32_t m = 1U << fold_bits;
    for (uint32_t j = threadIdx.x; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_fold_w[j]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < total_q; idx += stride) {
        const size_t q = dev_map_pair_range(q_ranges, num_ranges, idx);
        const size_t base = q << fold_bits;
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const size_t pos = base + j;
            if (pos >= len) break;
            const Fp dv = dev_read_jagged_fp(input, pos, chunk_start + pos);
            if (dv.v != 0ULL) {
                acc += dev_load_smem_ext(s_w, j) * dv;
            }
        }
        d_out[q] = acc;
    }
}

// Exact scalar residual W-fold over uncovered q-ranges (2D terms + unaligned/boundary 1D tails).
__global__ __launch_bounds__(256, 1) void jagged_sc_fold_w_scalar_ranges_kernel(
    uint64_t chunk_start,
    size_t len,
    uint32_t fold_bits,
    const ExtField* __restrict__ d_fold_w,
    const GpuJaggedSeg* __restrict__ segs,
    uint32_t num_segs,
    const uint32_t* __restrict__ seg_terms,
    const GpuJaggedActiveTerm* __restrict__ terms,
    const ExtField* __restrict__ eq_slab,
    const GpuJaggedPairRange* __restrict__ q_ranges,
    uint32_t num_ranges,
    size_t total_q,
    ExtField* __restrict__ w_out) {
    extern __shared__ uint64_t s_w[];
    const uint32_t m = 1U << fold_bits;
    for (uint32_t j = threadIdx.x; j < m; j += blockDim.x) {
        dev_store_smem_ext(s_w, j, d_fold_w[j]);
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gid; idx < total_q; idx += stride) {
        const size_t q = dev_map_pair_range(q_ranges, num_ranges, idx);
        const size_t base = q << fold_bits;
        if (base >= len) continue;
        const size_t rem = len - base;
        const uint32_t limit = (rem < static_cast<size_t>(m)) ? static_cast<uint32_t>(rem) : m;
        const uint64_t g_base = chunk_start + static_cast<uint64_t>(base);
        uint32_t seg_hint = dev_find_jagged_seg(segs, num_segs, g_base);
        ExtField acc = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < limit; ++j) {
            const ExtField wv = dev_eval_jagged_w_hint(
                g_base + static_cast<uint64_t>(j), seg_hint, segs, num_segs, seg_terms, terms, eq_slab);
            if (!wv.is_zero()) {
                acc += dev_load_smem_ext(s_w, j) * wv;
            }
        }
        if (!acc.is_zero()) {
            w_out[q] += acc;
        }
    }
}

// Range-restricted Round-0 scalar residual evaluator (touches ONLY pairs not covered by IMMA).
template <typename Input>
__global__ __launch_bounds__(256, 1) void jagged_sc_eval_fp_inline_ranges_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    const GpuJaggedPairRange* __restrict__ pair_ranges,
    uint32_t num_ranges,
    size_t total_pairs,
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

    for (size_t idx = gid; idx < total_pairs; idx += stride) {
        const size_t i = dev_map_pair_range(pair_ranges, num_ranges, idx);
        const size_t i0 = 2ULL * i;
        const uint32_t b_end = (i0 + 1ULL < len) ? 2U : 1U;
        const uint64_t g0 = chunk_start + static_cast<uint64_t>(i0);
        Fp d0 = Fp::zero();
        Fp d1 = Fp::zero();
#pragma unroll 1
        for (uint32_t b = 0U; b < b_end; ++b) {
            const Fp dv = dev_read_jagged_fp(input, i0 + static_cast<size_t>(b), g0 + static_cast<uint64_t>(b));
            if (b == 0U) {
                d0 = dv;
            } else {
                d1 = dv;
            }
        }
        if (d0.v == 0ULL && d1.v == 0ULL) continue;
        uint32_t seg_hint = dev_find_jagged_seg(segs, num_segs, g0);

#pragma unroll 1
        for (uint32_t b = 0U; b < b_end; ++b) {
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

// Range-restricted Round r >= 1 scalar residual evaluator (touches ONLY pairs not covered by IMMA).
template <typename Input>
__global__ __launch_bounds__(256) void jagged_sc_eval_folded_r_inline_ranges_kernel(
    Input input,
    uint64_t chunk_start,
    size_t len,
    const GpuJaggedPairRange* __restrict__ pair_ranges,
    uint32_t num_ranges,
    size_t total_pairs,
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

    for (size_t idx = gid; idx < total_pairs; idx += stride) {
        const size_t p = dev_map_pair_range(pair_ranges, num_ranges, idx);
        const size_t base0 = (2ULL * p) << fold_bits;
        const size_t base1 = base0 + static_cast<size_t>(m);

        ExtField d0 = ExtField::zero();
        ExtField d1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx0, chunk_start + idx0);
                if (dv.v != 0ULL) d0 += ew * dv;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
                const Fp dv = dev_read_jagged_fp(input, idx1, chunk_start + idx1);
                if (dv.v != 0ULL) d1 += ew * dv;
            }
        }
        if (d0.is_zero() && d1.is_zero()) continue;

        uint32_t seg_hint0 = dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base0));
        uint32_t seg_hint1 =
            (base1 < len) ? dev_find_jagged_seg(segs, num_segs, chunk_start + static_cast<uint64_t>(base1)) : num_segs;
        ExtField w0 = ExtField::zero();
        ExtField w1 = ExtField::zero();
#pragma unroll 1
        for (uint32_t j = 0U; j < m; ++j) {
            const ExtField ew = dev_load_smem_ext(s_w, j);
            const size_t idx0 = base0 + static_cast<size_t>(j);
            if (idx0 < len) {
                const ExtField wv = dev_eval_jagged_w_hint(
                    chunk_start + static_cast<uint64_t>(idx0), seg_hint0, segs, num_segs, seg_terms, terms, eq_slab);
                if (!wv.is_zero()) w0 += ew * wv;
            }
            const size_t idx1 = base1 + static_cast<size_t>(j);
            if (idx1 < len) {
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

bool jagged_imma_binary_ready() noexcept {
    static std::atomic<int> g_cached{-1};
    int val = g_cached.load(std::memory_order_acquire);
    if (val < 0) {
        cudaFuncAttributes attr{};
        const bool ok =
            (cudaFuncGetAttributes(&attr, jagged_imma_eval_r_kernel<0>) == cudaSuccess) && (attr.binaryVersion >= 80);
        if (!ok) (void)cudaGetLastError();
        val = ok ? 1 : 0;
        int expected = -1;
        (void)g_cached.compare_exchange_strong(expected, val, std::memory_order_acq_rel);
        val = g_cached.load(std::memory_order_acquire);
    }
    return val == 1;
}

}  // namespace

// ============================================================================
// Public Scratch Release, VRAM Query, and ScopedGpuTreeDataCache / SpanCache
// ============================================================================

void cuda_iop_release_device_scratch() noexcept {
    iop_ctx().release_device_scratch();
    cuda_release_idle_compact_decode_scratch();
}

void cuda_iop_release_scratch() noexcept {
    if (iop_arena_enabled_flag()) {
        // Retain d_arena, auxiliary scratch, and 64 MiB pinned h_stage[2] across consecutive Batch=B requests.
        iop_ctx().sync_streams_noexcept();
        return;
    }
    iop_ctx().release_scratch();
    cuda_release_compact_decode_scratch();
}

void cuda_set_iop_arena_enabled(bool enabled) noexcept {
    g_iop_arena_mode.store(enabled ? 1 : 0, std::memory_order_release);
}

bool cuda_is_iop_arena_enabled() noexcept {
    return iop_arena_enabled_flag();
}

void cuda_release_iop_arena() noexcept {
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
    if (iop_try_cuda_malloc(&d_ptr, bytes) != cudaSuccess) {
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
    if (iop_try_cuda_malloc(&d_ptr, bytes) != cudaSuccess) {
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
        if (iop_try_cuda_malloc(&ptr, bytes) != cudaSuccess) {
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

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, kChunkHalf / n_lo));
    const size_t cap_half = hi_cap * n_lo;
    const size_t cap_n = 2 * cap_half;

    DeviceBuf<ExtField> d_p0(cap_n, "malloc d_p0");
    DeviceBuf<ExtField> d_q0(cap_n, "malloc d_q0");
    DeviceBuf<ExtField> d_p1(cap_n, "malloc d_p1");
    DeviceBuf<ExtField> d_q1(cap_n, "malloc d_q1");
    ScopedAuxInUseGuard aux_guard(ctx);
    ctx.ensure_eq_bufs(n_lo, hi_cap);

    ctx.upload_host_to_dev(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField), false);
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};

    for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
        const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
        const size_t strip_half = hi_take * n_lo;
        const size_t strip_n = 2 * strip_half;
        const size_t elem_off = 2 * hi_off * n_lo;
        const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, hi_take, log2_n_lo, IopGpuContext::kMaxReduceBlocks);

        ctx.upload_host_to_dev(d_p0.get(), p0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q0.get(), q0.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_p1.get(), p1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(d_q1.get(), q1.data() + elem_off, strip_n * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, eq_hi.data() + hi_off, hi_take * sizeof(ExtField), false);

        logup_gkr_round_evals_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
            d_p0.get(), d_q0.get(), d_p1.get(), d_q1.get(), ctx.d_eq_lo, ctx.d_eq_hi,
            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, ctx.d_bout);
        check_cuda(cudaGetLastError(), "logup_gkr_round_evals_kernel");
        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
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

__global__ __launch_bounds__(256) void compact_row_dot_tile_kernel(
    const Fp* __restrict__ data,
    const ExtField* __restrict__ weights,
    size_t count,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_sum[8 * 3];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    ExtField acc = ExtField::zero();
    for (size_t i = gid; i < count; i += stride) {
        const Fp d = data[i];
        if (d.v != 0ULL) acc += weights[i] * d;
    }
    acc = dev_warp_reduce_ext(acc);
    if (lane == 0U) dev_store_smem_ext(s_sum, warp, acc);
    __syncthreads();
    if (warp == 0U) {
        ExtField b = (lane < 8U) ? dev_load_smem_ext(s_sum, lane) : ExtField::zero();
        b = dev_warp_reduce_ext(b);
        if (lane == 0U) block_out[blockIdx.x] = b;
    }
}

__global__ __launch_bounds__(256) void compact_row_dot_accum_kernel(
    const ExtField* __restrict__ block_out,
    unsigned num_blocks,
    ExtField* __restrict__ dst_elem) {
    __shared__ uint64_t s_sum[8 * 3];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    ExtField acc = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += blockDim.x) {
        acc += block_out[b];
    }
    acc = dev_warp_reduce_ext(acc);
    if (lane == 0U) dev_store_smem_ext(s_sum, warp, acc);
    __syncthreads();
    if (warp == 0U) {
        ExtField b = (lane < 8U) ? dev_load_smem_ext(s_sum, lane) : ExtField::zero();
        b = dev_warp_reduce_ext(b);
        if (lane == 0U) *dst_elem += b;
    }
}

}  // namespace

bool cuda_compact_fp_row_dots(const CompactFpRowSource& source, size_t offset, size_t row_stride,
                              std::span<const ExtField> weights, std::span<ExtField> row_dots) {
    if (row_dots.empty()) return true;
    if (weights.empty() || row_stride == 0ULL) {
        std::fill(row_dots.begin(), row_dots.end(), ExtField::zero());
        return true;
    }
    constexpr size_t kStripeElems = 1ULL << 22;  // 4M Fp = 32 MiB per double-buffer slot
    auto& ctx = iop_ctx();
    ctx.ensure_init();

    const size_t num_rows = row_dots.size();
    const size_t cols = weights.size();
    const size_t need = num_rows * row_stride;

    // Fast single-pass path when the whole slice fits inside one 32 MiB stripe.
    if (need <= kStripeElems) {
        const size_t bytes = need * sizeof(Fp) + weights.size_bytes() + row_dots.size_bytes();
        if (cuda_query_free_vram_bytes() < bytes + (128ULL << 20)) return false;
        DeviceBuf<Fp> data(need, "compact row projection data");
        DeviceBuf<ExtField> eq(cols, "compact row projection weights");
        DeviceBuf<ExtField> dots(num_rows, "compact row projection output");
        DualStreamGuard guard{ctx};
        if (!cuda_decode_compact_fp_range(source, offset, need, data.get(), ctx.stream)) return false;
        ctx.upload_host_to_dev(eq.get(), weights.data(), weights.size_bytes(), false);
        compact_row_dots_kernel<<<static_cast<unsigned>((num_rows + 7ULL) / 8ULL), 256, 0, ctx.stream>>>(
            data.get(), num_rows, row_stride, eq.get(), cols, dots.get());
        check_cuda(cudaGetLastError(), "compact row projection");
        check_cuda(cudaMemcpyAsync(row_dots.data(), dots.get(), row_dots.size_bytes(), cudaMemcpyDeviceToHost, ctx.stream),
                   "compact row projection D2H");
        check_cuda(cudaStreamSynchronize(ctx.stream), "compact row projection finish");
        ctx.clear_stage_pending_for_stream(ctx.stream);
        guard.active = false;
        return true;
    }

    // Multi-row double-buffered streaming when one row fits in a 32 MiB stripe.
    if (row_stride <= kStripeElems) {
        const size_t rows_per_chunk = std::max<size_t>(1ULL, kStripeElems / row_stride);
        const size_t chunk_elems = rows_per_chunk * row_stride;
        const size_t bytes = 2ULL * chunk_elems * sizeof(Fp) + weights.size_bytes() + row_dots.size_bytes();
        if (cuda_query_free_vram_bytes() < bytes + (128ULL << 20)) return false;
        DeviceBuf<Fp> data[2];
        data[0].alloc(chunk_elems, "compact row projection data0");
        data[1].alloc(chunk_elems, "compact row projection data1");
        DeviceBuf<ExtField> eq(cols, "compact row projection weights");
        DeviceBuf<ExtField> dots(num_rows, "compact row projection output");
        DualStreamGuard guard{ctx};
        ctx.upload_host_to_dev(eq.get(), weights.data(), weights.size_bytes(), false);
        check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "row_dots init comp0");
        check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "row_dots init comp1");
        auto prefetch = [&](size_t r_off, uint32_t slot) -> bool {
            const size_t r_take = std::min(rows_per_chunk, num_rows - r_off);
            check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "row_dots wait comp");
            if (!cuda_decode_compact_fp_range(source, offset + r_off * row_stride, r_take * row_stride,
                                              data[slot].get(), ctx.copy_stream)) {
                return false;
            }
            check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "row_dots rec h2d");
            return true;
        };
        if (!prefetch(0ULL, 0U)) return false;
        uint32_t slot = 0U;
        for (size_t r_off = 0ULL; r_off < num_rows; r_off += rows_per_chunk) {
            const size_t r_take = std::min(rows_per_chunk, num_rows - r_off);
            check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[slot], 0U), "row_dots wait h2d");
            compact_row_dots_kernel<<<static_cast<unsigned>((r_take + 7ULL) / 8ULL), 256, 0, ctx.stream>>>(
                data[slot].get(), r_take, row_stride, eq.get(), cols, dots.get() + r_off);
            check_cuda(cudaGetLastError(), "compact row projection streamed");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[slot], ctx.stream), "row_dots rec comp");
            if (r_off + rows_per_chunk < num_rows) {
                if (!prefetch(r_off + rows_per_chunk, slot ^ 1U)) return false;
            }
            slot ^= 1U;
        }
        check_cuda(cudaMemcpyAsync(row_dots.data(), dots.get(), row_dots.size_bytes(), cudaMemcpyDeviceToHost, ctx.stream),
                   "compact row projection streamed D2H");
        check_cuda(cudaStreamSynchronize(ctx.copy_stream), "compact row projection streamed copy sync");
        ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        check_cuda(cudaStreamSynchronize(ctx.stream), "compact row projection streamed finish");
        ctx.clear_stage_pending_for_stream(ctx.stream);
        guard.active = false;
        return true;
    }

    // Column-tiled double-buffered streaming for giant rows (e.g. k_data = 2^26..2^28 on T=512/1024).
    const size_t tile_cols = std::min(cols, kStripeElems);
    const size_t bytes = 2ULL * tile_cols * (sizeof(Fp) + sizeof(ExtField)) + row_dots.size_bytes();
    if (cuda_query_free_vram_bytes() < bytes + (128ULL << 20)) return false;
    DeviceBuf<Fp> data[2];
    DeviceBuf<ExtField> eq_tile[2];
    data[0].alloc(tile_cols, "compact row dot tile data0");
    data[1].alloc(tile_cols, "compact row dot tile data1");
    eq_tile[0].alloc(tile_cols, "compact row dot tile eq0");
    eq_tile[1].alloc(tile_cols, "compact row dot tile eq1");
    DeviceBuf<ExtField> dots(num_rows, "compact row dot tile out");
    DualStreamGuard guard{ctx};
    check_cuda(cudaMemsetAsync(dots.get(), 0, row_dots.size_bytes(), ctx.stream), "compact row dot zero");
    check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "row_dot_tile init comp0");
    check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "row_dot_tile init comp1");
    const size_t num_col_tiles = (cols + tile_cols - 1ULL) / tile_cols;
    const size_t total_steps = num_rows * num_col_tiles;
    auto prefetch_step = [&](size_t step, uint32_t slot) -> bool {
        const size_t r = step / num_col_tiles;
        const size_t c_off = (step % num_col_tiles) * tile_cols;
        const size_t c_take = std::min(tile_cols, cols - c_off);
        check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "row_dot_tile wait comp");
        if (!cuda_decode_compact_fp_range(source, offset + r * row_stride + c_off, c_take,
                                          data[slot].get(), ctx.copy_stream)) {
            return false;
        }
        ctx.upload_host_to_dev_on_stream(eq_tile[slot].get(), weights.data() + c_off,
                                         c_take * sizeof(ExtField), ctx.copy_stream, false);
        check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "row_dot_tile rec h2d");
        return true;
    };
    if (!prefetch_step(0ULL, 0U)) return false;
    for (size_t step = 0ULL; step < total_steps; ++step) {
        const uint32_t slot = static_cast<uint32_t>(step & 1ULL);
        const size_t r = step / num_col_tiles;
        const size_t c_off = (step % num_col_tiles) * tile_cols;
        const size_t c_take = std::min(tile_cols, cols - c_off);
        check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[slot], 0U), "row_dot_tile wait h2d");
        const unsigned blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (c_take + 255ULL) / 256ULL));
        compact_row_dot_tile_kernel<<<blocks, 256, 0, ctx.stream>>>(
            data[slot].get(), eq_tile[slot].get(), c_take, ctx.d_bout);
        compact_row_dot_accum_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, dots.get() + r);
        check_cuda(cudaGetLastError(), "compact row dot tile");
        check_cuda(cudaEventRecord(ctx.ev_comp_done[slot], ctx.stream), "row_dot_tile rec comp");
        if (step + 1ULL < total_steps) {
            if (!prefetch_step(step + 1ULL, slot ^ 1U)) return false;
        }
    }
    check_cuda(cudaMemcpyAsync(row_dots.data(), dots.get(), row_dots.size_bytes(), cudaMemcpyDeviceToHost, ctx.stream),
               "compact row dot tile D2H");
    check_cuda(cudaStreamSynchronize(ctx.copy_stream), "compact row dot tile copy sync");
    ctx.clear_stage_pending_for_stream(ctx.copy_stream);
    check_cuda(cudaStreamSynchronize(ctx.stream), "compact row dot tile finish");
    ctx.clear_stage_pending_for_stream(ctx.stream);
    guard.active = false;
    return true;
}

void cuda_download_zerocheck_fp(std::span<const Fp> device_data, std::span<Fp> host_data) {
    ARCHZKP_CHECK(device_data.size() == host_data.size());
    check_cuda(cudaMemcpy(host_data.data(), device_data.data(), device_data.size_bytes(),
                          cudaMemcpyDeviceToHost), "download zerocheck plane");
}

inline size_t zc_compact_elem_width(uint8_t mode) noexcept {
    switch (mode) {
        case 0U: return sizeof(Fp);
        case 1U:
        case 2U: return sizeof(uint8_t);
        case 3U: return sizeof(uint16_t);
        case 4U:
        case 5U: return sizeof(uint32_t);
        default: return sizeof(Fp);
    }
}

inline Fp host_decode_zc_compact_elem(const uint8_t* bytes, size_t idx, uint8_t mode) noexcept {
    switch (mode) {
        case 0U: {
            Fp v{};
            std::memcpy(&v, bytes + idx * sizeof(Fp), sizeof(Fp));
            return v;
        }
        case 1U:
            return Fp::from_raw_unchecked(static_cast<uint64_t>(bytes[idx]));
        case 2U:
            return Fp::from_raw_unchecked(static_cast<uint64_t>(bytes[idx]) << 12U);
        case 3U: {
            uint16_t v = 0U;
            std::memcpy(&v, bytes + idx * sizeof(uint16_t), sizeof(uint16_t));
            return Fp::from_raw_unchecked(static_cast<uint64_t>(v));
        }
        case 4U: {
            uint32_t v = 0U;
            std::memcpy(&v, bytes + idx * sizeof(uint32_t), sizeof(uint32_t));
            return Fp::from_raw_unchecked(static_cast<uint64_t>(v));
        }
        case 5U: {
            int32_t v = 0;
            std::memcpy(&v, bytes + idx * sizeof(int32_t), sizeof(int32_t));
            const int64_t wide = static_cast<int64_t>(v);
            return Fp::from_raw_unchecked(
                wide < 0 ? GOLDILOCKS_P - static_cast<uint64_t>(-wide) : static_cast<uint64_t>(wide));
        }
        default:
            return Fp::zero();
    }
}

struct CudaZeroCheckSession::Impl {
    struct ZcDeviceFp {
        const void* ptr = nullptr;
        size_t valid_len = 0ULL;
        uint8_t mode = 0U;
    };

    static ZcDeviceFp device_fp_view(const GpuZeroCheckColInput& col, const IopGpuContext& ctx,
                                     std::vector<std::shared_ptr<void>>* compact_device_owners = nullptr) {
        const size_t expected = size_t(1) << host_popcount_u64(col.bit_dep_mask);
        if (col.compact_fp.source != nullptr) {
            const auto& range = col.compact_fp;
            if (!valid_compact_range(range, expected)) return {};
            auto read = range.source->lock_device_segments_in_range(range.elem_offset, range.elem_count);
            auto resident = resident_compact_fp(range, read);
            if (resident.ptr == nullptr) return {};
            if (compact_device_owners != nullptr) {
                read.mark_cuda_work();
                compact_device_owners->push_back(std::move(resident.owner));
            }
            return ZcDeviceFp{resident.ptr, std::min(resident.count, expected), resident.mode};
        }
        if (!col.device_fp_data.empty()) {
            return ZcDeviceFp{col.device_fp_data.data(), col.device_fp_data.size(), 0U};
        }
        if (const Fp* cached = ctx.lookup_cached_dev_ptr(col.fp_data.data(), col.fp_data.size()); cached != nullptr) {
            return ZcDeviceFp{cached, col.fp_data.size(), 0U};
        }
        const void* compact_ptr = nullptr;
        uint8_t compact_mode = 0U;
        if (ctx.lookup_compact_dev_ptr(col.fp_data.data(), col.fp_data.size(), compact_ptr, compact_mode)) {
            return ZcDeviceFp{compact_ptr, col.fp_data.size(), compact_mode};
        }
        return {};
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
        uint8_t init_compact_mode = 0U;  // 0=fp64, 1=u8, 2=u8_4k, 3=u16, 4=u32, 5=i32_mod_p
        size_t init_valid_len = 0ULL;
        const Fp* host_fp_ptr = nullptr;
        CompactFpRange compact_fp{};
        const ExtField* host_ext_ptr = nullptr;
        const void* init_fp_ptr = nullptr;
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
    bool prog_zero_at_origin = false;
    uint32_t max_fp_sp = 8U;
    uint32_t prog_len = 0U;
    uint32_t fp_prog_len = 0U;
    uint32_t num_horner_weights = 0U;
    uint32_t factored_cols = 0U;
    uint32_t factored_linear = 0U;
    uint32_t factored_ext_muls = 0U;
    size_t factored_smem_full = 0ULL;
    size_t factored_smem_skip = 0ULL;
    ExtField factored_constant = ExtField::zero();
    uint32_t rpn_staged_cols = 0U;
    uint32_t rpn_ext_muls = 0U;
    size_t rpn_staged_smem = 0ULL;
    bool rpn_staged_ok = false;
    bool prefer_rpn_staged = false;
    std::array<ExtField, CudaZeroCheckSession::kMaxStreamRounds> saved_gammas{};
    std::vector<ExtField> h_tau;
    bool has_last_eval = false;
    bool last_eval_via_gpu_eq = false;
    uint32_t last_eval_round = UINT32_MAX;
    std::array<ExtField, 4> last_evals{};
    bool has_cur_claim = false;
    bool cur_claim_via_gpu_eq = false;
    uint32_t cur_claim_round = UINT32_MAX;
    ExtField cur_claim = ExtField::zero();
    double prof_r0_ms = 0.0;
    double prof_r1p_ms = 0.0;
    double prof_fold_ms = 0.0;
    uint32_t prof_eval_rounds = 0U;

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
    uint8_t* d_rpn_staged_cols = nullptr;
    GpuPolyInst* d_rpn_staged_prog = nullptr;
    ExtField* d_tau_local = nullptr;
    ExtField* d_col_fold_w = nullptr;  // (n_priv + n_pub) * 64 ExtFields for streamed multi-round folding

    std::vector<GpuZcColMeta> h_priv_meta;
    std::vector<GpuZcColMeta> h_pub_meta;

    ~Impl() {
        if (iop_profile_enabled() && ell >= 20U && prof_eval_rounds > 0U) {
            const char* ext_path = prefer_rpn_staged ? "rpn_staged" : (factored_cols > 0U ? "factored" : "rpn_ext");
            std::fprintf(stderr,
                         "[ARCHZKP_PROFILE] zerocheck ell=%u deg=%u eq=%u sr=%u sb=%u cols=%zu+%zu "
                         "ext_path=%s rpn_muls=%u fac_muls=%u r0_ms=%.2f r1p_ms=%.2f fold_ms=%.2f total_ms=%.2f\n",
                         ell, degree, is_eq_mode ? 1U : 0U, stream_rounds, strip_bits,
                         priv_cols.size(), pub_cols.size(), ext_path, rpn_ext_muls, factored_ext_muls,
                         prof_r0_ms, prof_r1p_ms, prof_fold_ms, prof_r0_ms + prof_r1p_ms + prof_fold_ms);
        }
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
                const bool cached = c.is_fp ? (device_fp_view(c, ctx).ptr != nullptr)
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

    enum class EvalPath : uint8_t {
        FP_VEC,
        FP_FALLBACK,
        HORNER_VEC,
        HORNER_FALLBACK,
        RPN_STAGED,
        FACTORED,
        RPN_EXT_FALLBACK
    };

    EvalPath select_eval_path(bool all_cur_fp) const noexcept {
        if (all_cur_fp && prog_is_pure_fp) {
            return (max_fp_sp <= 6U) ? EvalPath::FP_VEC : EvalPath::FP_FALLBACK;
        }
        if (all_cur_fp && prog_is_horner_fp) {
            return (max_fp_sp <= 6U) ? EvalPath::HORNER_VEC : EvalPath::HORNER_FALLBACK;
        }
        if (prefer_rpn_staged && rpn_staged_ok) {
            return EvalPath::RPN_STAGED;
        }
        if (factored_cols != 0U) {
            return EvalPath::FACTORED;
        }
        if (rpn_staged_ok) {
            return EvalPath::RPN_STAGED;
        }
        return EvalPath::RPN_EXT_FALLBACK;
    }

    struct EvalLaunchGrid {
        EvalPath path = EvalPath::RPN_EXT_FALLBACK;
        EqHiTaskGrid eq_grid{};
        unsigned num_blocks = 1U;
    };

    EvalLaunchGrid make_eval_grid(bool all_cur_fp,
                                  size_t pairs,
                                  size_t lo_mask,
                                  uint32_t log2_n_lo) const noexcept {
        EvalLaunchGrid out{};
        out.path = select_eval_path(all_cur_fp);
        const bool uses_eq_hi_grid = is_eq_mode &&
            (out.path == EvalPath::FP_VEC || out.path == EvalPath::HORNER_VEC ||
             out.path == EvalPath::RPN_STAGED || out.path == EvalPath::FACTORED);
        if (uses_eq_hi_grid) {
            const size_t n_lo = lo_mask + 1ULL;
            const size_t n_hi = pairs >> log2_n_lo;
            const size_t min_chunk =
                (out.path == EvalPath::RPN_STAGED || out.path == EvalPath::FACTORED) ? 128ULL : 256ULL;
            out.eq_grid = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks, min_chunk);
            out.num_blocks = out.eq_grid.num_blocks;
            return out;
        }
        const size_t per_block =
            (out.path == EvalPath::RPN_STAGED || out.path == EvalPath::FACTORED) ? kZcFactoredPairs : 256U;
        out.num_blocks = static_cast<unsigned>(std::min<size_t>(IopGpuContext::kMaxReduceBlocks,
                                                                (pairs + per_block - 1ULL) / per_block));
        return out;
    }

    void launch_rpn_eval(const EvalLaunchGrid& grid,
                         bool skip_k1,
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
        const unsigned num_blocks = grid.num_blocks;
        const size_t chunk_len = is_eq_mode ? grid.eq_grid.chunk_len : 0ULL;
        const uint32_t log2_chunks = is_eq_mode ? grid.eq_grid.log2_chunks : 0U;
        const size_t num_tasks = is_eq_mode ? grid.eq_grid.num_tasks : 0ULL;
        const uint8_t z_origin = prog_zero_at_origin ? 1U : 0U;

        if (grid.path == EvalPath::FP_VEC) {
            if (is_eq_mode) {
                if (degree == 1U) {
                    zc_rpn_eval_fp_vec_kernel<true, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                } else if (degree == 2U) {
                    zc_rpn_eval_fp_vec_kernel<true, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_vec_kernel<true, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                }
            } else {
                if (degree == 1U) {
                    zc_rpn_eval_fp_vec_kernel<false, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                } else if (degree == 2U) {
                    zc_rpn_eval_fp_vec_kernel<false, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_vec_kernel<false, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                }
            }
            check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_vec_kernel");
            return;
        }
        if (grid.path == EvalPath::FP_FALLBACK) {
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
            return;
        }
        if (grid.path == EvalPath::HORNER_VEC) {
            if (is_eq_mode) {
                if (degree == 1U) {
                    zc_rpn_eval_fp_horner_vec_kernel<true, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                } else if (degree == 2U) {
                    zc_rpn_eval_fp_horner_vec_kernel<true, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_horner_vec_kernel<true, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
                }
            } else {
                if (degree == 1U) {
                    zc_rpn_eval_fp_horner_vec_kernel<false, 1U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                } else if (degree == 2U) {
                    zc_rpn_eval_fp_horner_vec_kernel<false, 2U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                } else {
                    zc_rpn_eval_fp_horner_vec_kernel<false, 3U><<<num_blocks, 256, 0, ctx.stream>>>(
                        d_priv_meta, n_priv, d_pub_meta, n_pub, d_fp_prog, fp_prog_len,
                        d_horner_weights, num_horner_weights, z_origin,
                        nullptr, nullptr, 0U, 0ULL, 0U, 0ULL, dom_pairs, ctx.d_bout);
                }
            }
            check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_horner_vec_kernel");
            return;
        }
        if (grid.path == EvalPath::HORNER_FALLBACK) {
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
            return;
        }
        if (grid.path == EvalPath::RPN_STAGED) {
            auto launch_staged = [&]<bool Eq, uint32_t Degree, bool Skip>() {
                constexpr unsigned kThreads = (Skip ? Degree : (Degree + 1U)) * kZcFactoredPairs;
                zc_rpn_staged_ext_kernel<Eq, Degree, Skip><<<num_blocks, kThreads, rpn_staged_smem, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, d_rpn_staged_cols, rpn_staged_cols,
                    d_rpn_staged_prog, prog_len, elo, ehi, l2, chunk_len, log2_chunks, num_tasks,
                    dom_pairs, ctx.d_bout);
            };
            auto dispatch_deg = [&]<bool Eq, bool Skip>() {
                if (degree == 1U) launch_staged.template operator()<Eq, 1U, Skip>();
                else if (degree == 2U) launch_staged.template operator()<Eq, 2U, Skip>();
                else launch_staged.template operator()<Eq, 3U, Skip>();
            };
            if (is_eq_mode) {
                if (skip_k1) dispatch_deg.template operator()<true, true>();
                else dispatch_deg.template operator()<true, false>();
            } else {
                if (skip_k1) dispatch_deg.template operator()<false, true>();
                else dispatch_deg.template operator()<false, false>();
            }
            check_cuda(cudaGetLastError(), "zc_rpn_staged_ext_kernel");
            return;
        }
        if (grid.path == EvalPath::FACTORED) {
            const size_t f_smem = skip_k1 ? factored_smem_skip : factored_smem_full;
            auto launch_fac = [&]<bool Eq, uint32_t Degree, bool Skip>() {
                constexpr unsigned kThreads = (Skip ? Degree : (Degree + 1U)) * kZcFactoredPairs;
                zc_factored_ext_kernel<Eq, Degree, Skip><<<num_blocks, kThreads, f_smem, ctx.stream>>>(
                    d_priv_meta, n_priv, d_pub_meta, d_factored_cols, factored_cols, d_factored_linear, factored_linear,
                    d_factored_quadratic, d_factored_cubic, factored_constant,
                    elo, ehi, l2, chunk_len, log2_chunks, num_tasks, dom_pairs, ctx.d_bout);
            };
            if (is_eq_mode) {
                if (skip_k1) {
                    if (degree == 2U) launch_fac.template operator()<true, 2U, true>();
                    else launch_fac.template operator()<true, 3U, true>();
                } else {
                    if (degree == 2U) launch_fac.template operator()<true, 2U, false>();
                    else launch_fac.template operator()<true, 3U, false>();
                }
            } else {
                if (skip_k1) {
                    if (degree == 2U) launch_fac.template operator()<false, 2U, true>();
                    else launch_fac.template operator()<false, 3U, true>();
                } else {
                    if (degree == 2U) launch_fac.template operator()<false, 2U, false>();
                    else launch_fac.template operator()<false, 3U, false>();
                }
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
                         bool via_gpu_eq,
                         std::array<ExtField, 4>& evals_out) {
        const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
        auto& ctx = iop_ctx();
        const uint32_t rem = ell - 1U - r;
        const size_t half_dom = size_t(1) << rem;
        const bool want_skip_k1 = has_cur_claim && (cur_claim_round == r) &&
            (!is_eq_mode || (via_gpu_eq && cur_claim_via_gpu_eq && has_tau && !h_tau[r].is_zero()));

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

            if (r >= 2U) {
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

            const EvalLaunchGrid eval_grid = make_eval_grid(all_cur_fp, strip_pairs, lo_mask, log2_n_lo);
            const unsigned num_blocks = eval_grid.num_blocks;
            const bool eff_skip_k1 = want_skip_k1 &&
                (eval_grid.path == EvalPath::RPN_STAGED || eval_grid.path == EvalPath::FACTORED);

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

                    const void* raw_fp = nullptr;
                    uint64_t raw_valid = col.strip_len;
                    uint8_t raw_mode = 0U;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        raw_fp = col.is_fp ? static_cast<const void*>(col.d_strip_raw_fp[slot]) : nullptr;
                        raw_ext = col.is_fp ? nullptr : col.d_strip_raw_ext[slot];
                    } else if (col.is_fp) {
                        raw_mode = col.init_compact_mode;
                        raw_valid = (raw_off < col.init_valid_len)
                                        ? std::min<uint64_t>(col.strip_len, col.init_valid_len - raw_off)
                                        : 0ULL;
                        const size_t elem_w = zc_compact_elem_width(raw_mode);
                        raw_fp = (raw_valid > 0ULL)
                                     ? static_cast<const void*>(
                                           static_cast<const uint8_t*>(col.init_fp_ptr) + raw_off * elem_w)
                                     : col.init_fp_ptr;
                    } else {
                        raw_ext = col.init_ext_ptr + raw_off;
                    }

                    const uint64_t m_cur_strip = (col.mask & sb_low_mask) >> r;
                    h_meta[c].desc = make_bit_run_desc(m_cur_strip >> 1U, sb - 1U - r);
                    h_meta[c].has_lsb = ((m_cur_strip & 1ULL) != 0ULL) ? 1U : 0U;

                    if (r_bits == 0U) {
                        h_meta[c].is_fp = col.is_fp ? 1U : 0U;
                        h_meta[c].fp_ptr = raw_fp;
                        h_meta[c].ext_ptr = raw_ext;
                        h_meta[c].valid_len = col.is_fp ? raw_valid : ~0ULL;
                        h_meta[c].compact_mode = col.is_fp ? raw_mode : 0U;
                    } else {
                        if (c_hi_idx != col.last_fold_hi_idx) {
                            const size_t out_len = col.strip_len >> r_bits;
                            const unsigned fblocks = static_cast<unsigned>(
                                std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                            if (r_bits == 1U) {
                                const uint32_t single_bit = host_ctz_u64(col.mask & r_low_mask);
                                const ExtField g_only = saved_gammas[single_bit];
                                if (col.is_fp) {
                                    if (raw_mode == 0U && raw_valid >= 2ULL * out_len) {
                                        lift_fold_mle_fp_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                            static_cast<const Fp*>(raw_fp), out_len, g_only, col.d_strip_fold);
                                    } else {
                                        zc_lift_fold_compact_fp_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                            raw_fp, raw_mode, raw_valid, out_len, g_only, col.d_strip_fold);
                                    }
                                    check_cuda(cudaGetLastError(), "zc stream eval lift_fold_fp");
                                } else {
                                    fold_mle_ext_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                        raw_ext, out_len, g_only, col.d_strip_fold);
                                    check_cuda(cudaGetLastError(), "zc stream eval fold_ext");
                                }
                            } else {
                                const ExtField* d_w = d_col_fold_w + (col_w_base + c) * 64ULL;
                                if (col.is_fp) {
                                    zc_fold_multi_fp_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                        raw_fp, raw_mode, raw_valid, out_len, r_bits, d_w, col.d_strip_fold);
                                    check_cuda(cudaGetLastError(), "zc_fold_multi_fp_kernel");
                                } else {
                                    zc_fold_multi_ext_kernel<<<fblocks, 256, 0, ctx.stream>>>(
                                        raw_ext, out_len, r_bits, d_w, col.d_strip_fold);
                                    check_cuda(cudaGetLastError(), "zc_fold_multi_ext_kernel");
                                }
                            }
                            col.last_fold_hi_idx = c_hi_idx;
                        }
                        h_meta[c].is_fp = 0U;
                        h_meta[c].fp_ptr = nullptr;
                        h_meta[c].ext_ptr = col.d_strip_fold;
                        h_meta[c].valid_len = ~0ULL;
                        h_meta[c].compact_mode = 0U;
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
                    launch_rpn_eval(eval_grid, eff_skip_k1, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx);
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
                    launch_rpn_eval(eval_grid, eff_skip_k1, d_elo, d_ehi_strip, lo_mask, log2_n_lo, strip_pairs, ctx);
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
            if (eff_skip_k1) {
                evals_out[1] = is_eq_mode
                                   ? (evals_out[0] + (cur_claim - evals_out[0]) * h_tau[r].inv())
                                   : (cur_claim - evals_out[0]);
            }
            last_evals = evals_out;
            last_eval_round = r;
            last_eval_via_gpu_eq = via_gpu_eq;
            has_last_eval = true;
            if (iop_profile_enabled()) {
                const double dt = iop_now_ms() - t0_prof;
                if (r == 0U) prof_r0_ms += dt;
                else prof_r1p_ms += dt;
                ++prof_eval_rounds;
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
                h_meta[c].valid_len = cols[c].is_fp ? static_cast<uint64_t>(cols[c].init_valid_len) : ~0ULL;
                h_meta[c].is_fp = cols[c].is_fp ? 1U : 0U;
                h_meta[c].has_lsb = ((m_cur & 1ULL) != 0ULL) ? 1U : 0U;
                h_meta[c].compact_mode = cols[c].is_fp ? cols[c].init_compact_mode : 0U;
                if (!cols[c].is_fp) all_cur_fp = false;
            }
            check_cuda(cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta),
                                       cudaMemcpyHostToDevice, ctx.stream),
                       "memcpy zc d_meta");
        };
        fill_meta(priv_cols, h_priv_meta, d_priv_meta);
        fill_meta(pub_cols, h_pub_meta, d_pub_meta);

        const EvalLaunchGrid eval_grid = make_eval_grid(all_cur_fp, half_dom, lo_mask, log2_n_lo);
        const unsigned num_blocks = eval_grid.num_blocks;
        const bool eff_skip_k1 = want_skip_k1 &&
            (eval_grid.path == EvalPath::RPN_STAGED || eval_grid.path == EvalPath::FACTORED);

        launch_rpn_eval(eval_grid, eff_skip_k1, d_elo, d_ehi, lo_mask, log2_n_lo, half_dom, ctx);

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
        if (eff_skip_k1) {
            evals_out[1] = is_eq_mode
                               ? (evals_out[0] + (cur_claim - evals_out[0]) * h_tau[r].inv())
                               : (cur_claim - evals_out[0]);
        }
        last_evals = evals_out;
        last_eval_round = r;
        last_eval_via_gpu_eq = via_gpu_eq;
        has_last_eval = true;
        if (iop_profile_enabled()) {
            const double dt = iop_now_ms() - t0_prof;
            if (r == 0U) prof_r0_ms += dt;
            else prof_r1p_ms += dt;
            ++prof_eval_rounds;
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
                cached = (Impl::device_fp_view(c, ctx).ptr != nullptr);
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

    impl_->prog_zero_at_origin = eval_gpu_poly_prog_is_zero_at_origin(prog);
    std::vector<GpuPolyInstFp> h_fp_prog;
    std::vector<ExtField> h_horner_weights;
    compile_fp_rpn_variants(prog, impl_->prog_is_pure_fp, impl_->prog_is_horner_fp, impl_->max_fp_sp,
                            h_fp_prog, h_horner_weights);
    impl_->fp_prog_len = static_cast<uint32_t>(h_fp_prog.size());
    impl_->num_horner_weights = static_cast<uint32_t>(h_horner_weights.size());

    auto rpn_staged = compile_zc_rpn_staged(prog, static_cast<uint32_t>(priv_cols.size()));
    if (!rpn_staged.prog.empty()) {
        const size_t values_u64 =
            (rpn_staged.columns.size() * 2ULL + (is_eq_mode ? 1ULL : 0ULL)) * (3ULL * kZcFactoredPairs);
        const size_t prog_bytes_aligned = ((rpn_staged.prog.size() * sizeof(GpuPolyInst)) + 15ULL) & ~15ULL;
        const size_t staged_bytes =
            values_u64 * sizeof(uint64_t) + prog_bytes_aligned + rpn_staged.columns.size() * sizeof(GpuZcColMeta);
        auto set_staged_smem = [&]<bool Eq>() -> bool {
            if (degree == 1U) {
                return zc_rpn_staged_set_smem<Eq, 1U, false>(staged_bytes) &&
                       zc_rpn_staged_set_smem<Eq, 1U, true>(staged_bytes);
            }
            if (degree == 2U) {
                return zc_rpn_staged_set_smem<Eq, 2U, false>(staged_bytes) &&
                       zc_rpn_staged_set_smem<Eq, 2U, true>(staged_bytes);
            }
            return zc_rpn_staged_set_smem<Eq, 3U, false>(staged_bytes) &&
                   zc_rpn_staged_set_smem<Eq, 3U, true>(staged_bytes);
        };
        const bool staged_ok = is_eq_mode ? set_staged_smem.template operator()<true>()
                                          : set_staged_smem.template operator()<false>();
        if (staged_ok) {
            impl_->rpn_staged_ok = true;
            impl_->rpn_staged_smem = staged_bytes;
            impl_->rpn_staged_cols = static_cast<uint32_t>(rpn_staged.columns.size());
            impl_->rpn_ext_muls = rpn_staged.ext_muls;
        } else {
            rpn_staged = {};
        }
    }

    auto factored = compile_zc_factored(prog, degree, static_cast<uint32_t>(priv_cols.size()));
    if (!factored.columns.empty()) {
        const size_t planes_full = factored.columns.size() * (degree + 1U) + (is_eq_mode ? 1U : 0U);
        const size_t planes_skip = factored.columns.size() * degree + (is_eq_mode ? 1U : 0U);
        const size_t bytes_full = planes_full * kZcFactoredPairs * sizeof(ExtField);
        const size_t bytes_skip = planes_skip * kZcFactoredPairs * sizeof(ExtField);
        const bool shared_ok = is_eq_mode
            ? (degree == 2U
                   ? (zc_factored_set_smem<true, 2U, false>(bytes_full) &&
                      zc_factored_set_smem<true, 2U, true>(bytes_skip))
                   : (zc_factored_set_smem<true, 3U, false>(bytes_full) &&
                      zc_factored_set_smem<true, 3U, true>(bytes_skip)))
            : (degree == 2U
                   ? (zc_factored_set_smem<false, 2U, false>(bytes_full) &&
                      zc_factored_set_smem<false, 2U, true>(bytes_skip))
                   : (zc_factored_set_smem<false, 3U, false>(bytes_full) &&
                      zc_factored_set_smem<false, 3U, true>(bytes_skip)));
        if (shared_ok) {
            impl_->factored_smem_full = bytes_full;
            impl_->factored_smem_skip = bytes_skip;
            impl_->factored_cols = static_cast<uint32_t>(factored.columns.size());
            impl_->factored_linear = static_cast<uint32_t>(factored.linear.size());
            impl_->factored_ext_muls = static_cast<uint32_t>(
                factored.linear.size() + factored.quadratic.size() + factored.cubic.size());
            impl_->factored_constant = factored.constant;
        } else {
            factored = {};
        }
    }

    // Factored SMEM evaluator (now with SkipK1 + eq_hi factoring + zero-skip!) beats RPN interpreter
    // on every factored gate; reserve zc_rpn_staged_ext_kernel for gates that cannot be factored.
    impl_->prefer_rpn_staged = impl_->rpn_staged_ok && (impl_->factored_cols == 0U);
    if (impl_->prefer_rpn_staged) {
        factored = {};
        impl_->factored_cols = 0U;
        impl_->factored_linear = 0U;
    } else if (impl_->factored_cols > 0U) {
        rpn_staged = {};
        impl_->rpn_staged_ok = false;
        impl_->rpn_staged_cols = 0U;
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
    const size_t off_rpn_staged_cols = (impl_->rpn_staged_ok && !rpn_staged.columns.empty())
                                           ? reserve(rpn_staged.columns.size())
                                           : 0ULL;
    const size_t off_rpn_staged_prog = (impl_->rpn_staged_ok && !rpn_staged.prog.empty())
                                           ? reserve(rpn_staged.prog.size() * sizeof(GpuPolyInst))
                                           : 0ULL;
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
        const void* cached_fp = nullptr;
        size_t cached_valid_len = 0ULL;
        uint8_t cached_compact_mode = 0U;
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
                const auto dev_view = Impl::device_fp_view(src[c], ctx, &impl_->compact_device_owners);
                cp.cached_fp = dev_view.ptr;
                cp.cached_valid_len = dev_view.valid_len;
                cp.cached_compact_mode = dev_view.mode;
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
    if (impl_->rpn_staged_ok) {
        if (!rpn_staged.columns.empty()) {
            impl_->d_rpn_staged_cols = base + off_rpn_staged_cols;
            ctx.upload_host_to_dev(impl_->d_rpn_staged_cols, rpn_staged.columns.data(), rpn_staged.columns.size(), false);
        }
        impl_->d_rpn_staged_prog = reinterpret_cast<GpuPolyInst*>(base + off_rpn_staged_prog);
        check_cuda(cudaMemcpyAsync(impl_->d_rpn_staged_prog, rpn_staged.prog.data(),
                                   rpn_staged.prog.size() * sizeof(GpuPolyInst), cudaMemcpyHostToDevice, ctx.stream),
                   "memcpy zc d_rpn_staged_prog");
    }
    if (!tau.empty()) {
        ARCHZKP_CHECK(tau.size() == ell);
        impl_->h_tau.assign(tau.begin(), tau.end());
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
                    dc.init_valid_len = cp.cached_valid_len;
                    dc.init_compact_mode = cp.cached_compact_mode;
                } else if (cp.is_streamed_host) {
                    dc.d_strip_raw_fp[0] = reinterpret_cast<Fp*>(base + cp.off_strip_raw[0]);
                    dc.d_strip_raw_fp[1] = reinterpret_cast<Fp*>(base + cp.off_strip_raw[1]);
                    dc.init_valid_len = cp.expected;
                    dc.init_compact_mode = 0U;
                } else {
                    auto* dst_fp = reinterpret_cast<Fp*>(base + cp.off_init);
                    dc.init_fp_ptr = dst_fp;
                    dc.init_valid_len = cp.expected;
                    dc.init_compact_mode = 0U;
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
    ScopedAuxInUseGuard aux_guard(ctx, impl_->is_eq_mode);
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

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, false, evals_out);
}

void CudaZeroCheckSession::eval_round_gpu_eq(uint32_t r, std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->ell - 1U - r;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    const ExtField* d_elo = nullptr;
    const ExtField* d_ehi = nullptr;
    ScopedAuxInUseGuard aux_guard(ctx, impl_->is_eq_mode);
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

    impl_->eval_round_impl(r, d_elo, d_ehi, lo_mask, log2_n_lo, true, evals_out);
}

void CudaZeroCheckSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
    if (impl_->has_last_eval && impl_->last_eval_round == r) {
        impl_->cur_claim = eval_poly_deg_at_gamma(impl_->degree, impl_->last_evals, gamma_r);
        impl_->cur_claim_round = r + 1U;
        impl_->cur_claim_via_gpu_eq = impl_->last_eval_via_gpu_eq;
        impl_->has_cur_claim = true;
    } else {
        impl_->has_cur_claim = false;
    }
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

                    const void* raw_fp = nullptr;
                    uint64_t raw_valid = col.strip_len;
                    uint8_t raw_mode = 0U;
                    const ExtField* raw_ext = nullptr;
                    if (col.is_streamed_host) {
                        raw_fp = col.is_fp ? static_cast<const void*>(col.d_strip_raw_fp[slot]) : nullptr;
                        raw_ext = col.is_fp ? nullptr : col.d_strip_raw_ext[slot];
                    } else if (col.is_fp) {
                        raw_mode = col.init_compact_mode;
                        raw_valid = (raw_off < col.init_valid_len)
                                        ? std::min<uint64_t>(col.strip_len, col.init_valid_len - raw_off)
                                        : 0ULL;
                        const size_t elem_w = zc_compact_elem_width(raw_mode);
                        raw_fp = (raw_valid > 0ULL)
                                     ? static_cast<const void*>(
                                           static_cast<const uint8_t*>(col.init_fp_ptr) + raw_off * elem_w)
                                     : col.init_fp_ptr;
                    } else {
                        raw_ext = col.init_ext_ptr + raw_off;
                    }

                    const unsigned blocks = static_cast<unsigned>(
                        std::min<size_t>((out_len + 255ULL) / 256ULL, 65535ULL));
                    if (col.s_bits == 1U) {
                        const ExtField g_only = impl_->saved_gammas[col.first_s_bit];
                        if (col.is_fp) {
                            if (raw_mode == 0U && raw_valid >= 2ULL * out_len) {
                                lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                    static_cast<const Fp*>(raw_fp), out_len, g_only, col.buf_a + out_off);
                            } else {
                                zc_lift_fold_compact_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                                    raw_fp, raw_mode, raw_valid, out_len, g_only, col.buf_a + out_off);
                            }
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
                                raw_fp, raw_mode, raw_valid, out_len, col.s_bits, d_w, col.buf_a + out_off);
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
        if (iop_profile_enabled()) {
            impl_->prof_fold_ms += iop_now_ms() - t0_prof;
        }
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
                    if (col.init_compact_mode == 0U && col.init_valid_len >= 2ULL * nh) {
                        lift_fold_mle_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                            static_cast<const Fp*>(col.init_fp_ptr), nh, gamma_r, col.buf_a);
                    } else {
                        zc_lift_fold_compact_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                            col.init_fp_ptr, col.init_compact_mode, col.init_valid_len, nh, gamma_r, col.buf_a);
                    }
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
    if (iop_profile_enabled()) {
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc prof fold_round");
        impl_->prof_fold_ms += iop_now_ms() - t0_prof;
    }
}

void CudaZeroCheckSession::download_state(std::vector<std::vector<ExtField>>& priv_ext_out,
                                          std::vector<std::vector<ExtField>>& pub_ext_out) {
    auto& ctx = iop_ctx();
    struct FpDownloadJob {
        size_t col_idx = 0ULL;
        size_t copy_elems = 0ULL;
        uint8_t mode = 0U;
        std::vector<uint8_t> raw_bytes;
    };
    std::vector<FpDownloadJob> fp_priv_tmp;
    std::vector<FpDownloadJob> fp_pub_tmp;

    priv_ext_out.resize(impl_->priv_cols.size());
    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        priv_ext_out[c].assign(col.cur_len, ExtField::zero());
        if (col.is_fp) {
            const size_t copy_n = std::min(col.cur_len, col.init_valid_len);
            const size_t elem_w = zc_compact_elem_width(col.init_compact_mode);
            if (copy_n > 0ULL) {
                fp_priv_tmp.push_back(FpDownloadJob{c, copy_n, col.init_compact_mode, std::vector<uint8_t>(copy_n * elem_w)});
                check_cuda(cudaMemcpyAsync(fp_priv_tmp.back().raw_bytes.data(), col.init_fp_ptr,
                                           copy_n * elem_w, cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy zc dl priv fp");
            }
        } else {
            check_cuda(cudaMemcpyAsync(priv_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl priv ext");
        }
    }

    pub_ext_out.resize(impl_->pub_cols.size());
    for (size_t c = 0; c < impl_->pub_cols.size(); ++c) {
        const auto& col = impl_->pub_cols[c];
        pub_ext_out[c].assign(col.cur_len, ExtField::zero());
        if (col.is_fp) {
            const size_t copy_n = std::min(col.cur_len, col.init_valid_len);
            const size_t elem_w = zc_compact_elem_width(col.init_compact_mode);
            if (copy_n > 0ULL) {
                fp_pub_tmp.push_back(FpDownloadJob{c, copy_n, col.init_compact_mode, std::vector<uint8_t>(copy_n * elem_w)});
                check_cuda(cudaMemcpyAsync(fp_pub_tmp.back().raw_bytes.data(), col.init_fp_ptr,
                                           copy_n * elem_w, cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy zc dl pub fp");
            }
        } else {
            check_cuda(cudaMemcpyAsync(pub_ext_out[c].data(), col.cur_ext_ptr(),
                                       col.cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc dl pub ext");
        }
    }

    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc download_state");

    for (const auto& job : fp_priv_tmp) {
        for (size_t i = 0; i < job.copy_elems; ++i) {
            priv_ext_out[job.col_idx][i] = ExtField(host_decode_zc_compact_elem(job.raw_bytes.data(), i, job.mode));
        }
    }
    for (const auto& job : fp_pub_tmp) {
        for (size_t i = 0; i < job.copy_elems; ++i) {
            pub_ext_out[job.col_idx][i] = ExtField(host_decode_zc_compact_elem(job.raw_bytes.data(), i, job.mode));
        }
    }
}

void CudaZeroCheckSession::fetch_endpoints(std::span<ExtField> priv_end_out,
                                           std::span<ExtField> pub_end_out) {
    ARCHZKP_CHECK(priv_end_out.size() == impl_->priv_cols.size());
    ARCHZKP_CHECK(pub_end_out.size() == impl_->pub_cols.size());
    auto& ctx = iop_ctx();
    struct FpEndJob {
        size_t col_idx = 0ULL;
        uint8_t mode = 0U;
        std::array<uint8_t, 8> raw{};
    };
    std::vector<FpEndJob> fp_priv_vals, fp_pub_vals;
    fp_priv_vals.reserve(impl_->priv_cols.size());
    fp_pub_vals.reserve(impl_->pub_cols.size());

    for (size_t c = 0; c < impl_->priv_cols.size(); ++c) {
        const auto& col = impl_->priv_cols[c];
        ARCHZKP_CHECK(col.cur_len == 1);
        if (col.is_fp) {
            if (col.init_valid_len == 0ULL) {
                priv_end_out[c] = ExtField::zero();
            } else {
                const size_t elem_w = zc_compact_elem_width(col.init_compact_mode);
                fp_priv_vals.push_back(FpEndJob{c, col.init_compact_mode, {}});
                check_cuda(cudaMemcpyAsync(fp_priv_vals.back().raw.data(), col.init_fp_ptr, elem_w,
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy zc end fp");
            }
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
            if (col.init_valid_len == 0ULL) {
                pub_end_out[c] = ExtField::zero();
            } else {
                const size_t elem_w = zc_compact_elem_width(col.init_compact_mode);
                fp_pub_vals.push_back(FpEndJob{c, col.init_compact_mode, {}});
                check_cuda(cudaMemcpyAsync(fp_pub_vals.back().raw.data(), col.init_fp_ptr, elem_w,
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy zc end pub fp");
            }
        } else {
            check_cuda(cudaMemcpyAsync(&pub_end_out[c], col.cur_ext_ptr(), sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "memcpy zc end pub ext");
        }
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync zc fetch_endpoints");
    for (const auto& job : fp_priv_vals) {
        priv_end_out[job.col_idx] = ExtField(host_decode_zc_compact_elem(job.raw.data(), 0ULL, job.mode));
    }
    for (const auto& job : fp_pub_vals) {
        pub_end_out[job.col_idx] = ExtField(host_decode_zc_compact_elem(job.raw.data(), 0ULL, job.mode));
    }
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
            if (iop_try_cuda_malloc_typed(&slab, cache_bytes) == cudaSuccess) {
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
        // Wave-2 Pass-1 Fast Path: O(1)-ExtMul GPU Histogram Root Reduction for resident U8/U16 unit_fp_fast trees!
        if (bundle.is_unit_fp_fast && !bundle.any_streamed) {
            const uint64_t half_rows = src.num_rows >> 1U;
            const GpuLogUpColDev col0 = bundle.val_holders[0].prepare_strip(half_rows, 0ULL, half_rows, ctx);
            if ((col0.is_fast_identity != 0U || col0.is_fast_msb_pair != 0U) &&
                (col0.compact_mode == 1U || col0.compact_mode == 3U) && col0.fp_ptr != nullptr) {
                const double t0_hist = iop_profile_enabled() ? iop_now_ms() : 0.0;
                const bool is_msb = (col0.is_fast_msb_pair != 0U);
                const bool is_u16 = (col0.compact_mode == 3U);
                const uint64_t logical_cnt = is_msb ? half_rows : src.num_rows;
                const uint64_t valid_n = std::min<uint64_t>(col0.valid_len, logical_cnt);
                const uint64_t pad_zeros = logical_cnt - valid_n;
                const uint32_t num_bins = is_u16 ? 65536U : 256U;
                const uint32_t num_replicas = is_u16 ? 8U : 1U;
                const uint32_t red_blocks = (num_bins + 255U) / 256U;

                const size_t hist_bytes = align_up_256(static_cast<size_t>(num_replicas) * num_bins * sizeof(unsigned long long));
                const size_t bp_bytes = align_up_256(static_cast<size_t>(red_blocks) * sizeof(ExtField));
                const size_t total_hist_slab = hist_bytes + 2ULL * bp_bytes;
                DeviceBuf<uint8_t> owned_hist;
                struct HistArenaGuard {
                    bool borrowed = false;
                    ~HistArenaGuard() { iop_ctx().release_arena(borrowed); }
                } h_arena;
                uint8_t* h_slab = ctx.acquire_arena(total_hist_slab, owned_hist, h_arena.borrowed);
                auto* d_hist = reinterpret_cast<unsigned long long*>(h_slab);
                auto* d_bp = reinterpret_cast<ExtField*>(h_slab + hist_bytes);
                auto* d_bq = reinterpret_cast<ExtField*>(h_slab + hist_bytes + bp_bytes);
                DualStreamGuard sync_hist_on_error{ctx};

                check_cuda(cudaMemsetAsync(d_hist, 0, static_cast<size_t>(num_replicas) * num_bins * sizeof(unsigned long long),
                                           ctx.stream),
                           "memset lu_root hist");
                if (valid_n > 0ULL) {
                    if (is_u16) {
                        const uint64_t n_vec = (valid_n + 7ULL) >> 3U;
                        const unsigned hblocks = static_cast<unsigned>(std::min<uint64_t>(2048ULL, std::max<uint64_t>(1ULL, (n_vec + 255ULL) / 256ULL)));
                        logup_gkr_hist_u16_kernel<<<hblocks, 256, 0, ctx.stream>>>(
                            static_cast<const uint8_t*>(col0.fp_ptr), valid_n, d_hist);
                        check_cuda(cudaGetLastError(), "logup_gkr_hist_u16_kernel");
                    } else {
                        const uint64_t n_vec = (valid_n + 15ULL) >> 4U;
                        const unsigned hblocks = static_cast<unsigned>(std::min<uint64_t>(2048ULL, std::max<uint64_t>(1ULL, (n_vec + 255ULL) / 256ULL)));
                        logup_gkr_hist_u8_kernel<<<hblocks, 256, 0, ctx.stream>>>(
                            static_cast<const uint8_t*>(col0.fp_ptr), valid_n, d_hist);
                        check_cuda(cudaGetLastError(), "logup_gkr_hist_u8_kernel");
                    }
                }
                logup_gkr_reduce_hist_bins_kernel<<<red_blocks, 256, 0, ctx.stream>>>(
                    d_hist, num_bins, num_replicas, pad_zeros, bundle.gamma, bundle.gamma_is_base,
                    is_msb ? 1U : 0U, col0.pair_scale, d_bp, d_bq, ctx.d_pole);
                check_cuda(cudaGetLastError(), "logup_gkr_reduce_hist_bins_kernel");
                logup_gkr_reduce_pairs_final_kernel<<<1, 256, 0, ctx.stream>>>(d_bp, d_bq, red_blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "logup_gkr_reduce_pairs_final_kernel");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 2ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "copy lu_root hist acc2");
                const auto root = finish();
                sync_hist_on_error.active = false;
                if (iop_profile_enabled() && ell >= 24U) {
                    std::fprintf(stderr,
                                 "[ARCHZKP_PROFILE] logup_root_hist ell=%u mode=%u msb=%d valid=%llu pad=%llu ms=%.3f\n",
                                 ell, static_cast<unsigned>(col0.compact_mode), is_msb ? 1 : 0,
                                 static_cast<unsigned long long>(valid_n),
                                 static_cast<unsigned long long>(pad_zeros),
                                 iop_now_ms() - t0_hist);
                }
                return root;
            }
        }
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
    bool active_is_msb_pair_d0 = false;
    Fp msb_pair_scale = Fp::zero();
    ExtField msb_c_aff = ExtField::zero();
    bool bottom_cached_in_strip = false;
    bool cur_in_slab_or_strip = false;
    bool has_tau = false;
    ScopedTauInUseGuard tau_guard;
    size_t cur_len = 0ULL;
    std::array<ExtField, kMaxLayerStreamRounds> saved_gammas{};

    // (f0, c2) claim-recovery state for r >= 1 under eval_layer_round_gpu_eq
    std::vector<ExtField> cur_tau_host;
    std::array<ExtField, 3> last_evals{};
    uint32_t last_eval_round = UINT32_MAX;
    bool last_eval_used_gpu_eq = false;
    ExtField cur_claim = ExtField::zero();
    uint32_t cur_claim_round = UINT32_MAX;
    bool has_cur_claim = false;

    // Deferred resident fold state (fused into next eval_layer_round* to eliminate 100% of eval HBM3 reads!)
    bool pending_fold = false;
    bool pending_fold_from_slab = false;
    ExtField pending_fold_gamma = ExtField::zero();
    size_t pending_fold_out_len = 0ULL;

    // Optional ARCHZKP_PROFILE=1 internal sub-timers
    double prof_build_ms = 0.0;
    double prof_phase_a_ms = 0.0;
    double prof_d0_ms = 0.0;
    double prof_d1_ms = 0.0;
    double prof_d2_ms = 0.0;
    double prof_d3p_ms = 0.0;
    bool prof_saw_msb_d0 = false;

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
        if (iop_profile_enabled() && ell >= 24U) {
            std::fprintf(stderr,
                         "[ARCHZKP_PROFILE] logup_tree ell=%u rb=%u msb=%d build=%.2f phase_a=%.2f d0=%.2f d1=%.2f d2=%.2f d3p=%.2f\n",
                         ell, rebuilt, prof_saw_msb_d0 ? 1 : 0,
                         prof_build_ms, prof_phase_a_ms, prof_d0_ms, prof_d1_ms, prof_d2_ms, prof_d3p_ms);
        }
        auto& ctx = iop_ctx();
        if (!src_bundle.compact_device_owners.empty() || has_tau) {
            const DualStreamGuard sync{ctx};
        }
        tau_guard.reset();
        has_tau = false;
        ctx.release_arena(borrowed_arena);
    }

    void prof_add_layer_ms(double dt) noexcept {
        if (!active_is_phase_b) prof_phase_a_ms += dt;
        else if (active_leaf_depth == 0U) prof_d0_ms += dt;
        else if (active_leaf_depth == 1U) prof_d1_ms += dt;
        else if (active_leaf_depth == 2U) prof_d2_ms += dt;
        else prof_d3p_ms += dt;
    }

    void flush_pending_fold() {
        if (!pending_fold) return;
        auto& ctx = iop_ctx();
        const size_t nh = pending_fold_out_len;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
        if (pending_fold_from_slab) {
            logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                slab_p0, slab_q0, slab_p1, slab_q1, nh, pending_fold_gamma,
                d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1);
            check_cuda(cudaGetLastError(), "gkr_tree flush phase_a r0 fold4");
        } else if (active_is_msb_pair_d0) {
            fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
                d_cur_q0, nh, pending_fold_gamma, d_nxt_q0);
            check_cuda(cudaGetLastError(), "gkr_tree flush fold1_msb");
            std::swap(d_cur_q0, d_nxt_q0);
        } else if (active_is_unit_p) {
            logup_gkr_fold2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                d_cur_q0, d_cur_q1, nh, pending_fold_gamma, d_nxt_q0, d_nxt_q1);
            check_cuda(cudaGetLastError(), "gkr_tree flush fold2");
            std::swap(d_cur_q0, d_nxt_q0);
            std::swap(d_cur_q1, d_nxt_q1);
        } else {
            logup_gkr_fold4_kernel<<<blocks, 256, 0, ctx.stream>>>(
                d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1, nh, pending_fold_gamma,
                d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1);
            check_cuda(cudaGetLastError(), "gkr_tree flush fold4");
            std::swap(d_cur_p0, d_nxt_p0);
            std::swap(d_cur_q0, d_nxt_q0);
            std::swap(d_cur_p1, d_nxt_p1);
            std::swap(d_cur_q1, d_nxt_q1);
        }
        pending_fold = false;
        pending_fold_from_slab = false;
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

    static uint32_t choose_phase_b_S_msb_d0(uint32_t k, uint64_t budget_bytes) noexcept {
        const uint32_t max_s = std::min(k, kMaxLayerStreamRounds);
        const size_t half_k = size_t(1) << k;
        for (uint32_t s = 1U; s <= max_s; ++s) {
            const size_t cap_cur = std::max<size_t>(1, half_k >> s);
            const size_t cap_nxt = std::max<size_t>(1, half_k >> (s + 1U));
            const size_t need = align_up_256(align_up_256(cap_cur * sizeof(ExtField)) + cap_nxt * sizeof(ExtField));
            if (need <= budget_bytes) return s;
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
            ctx.release_device_scratch();
        }
        arena_base = ctx.acquire_arena(arena_bytes, owned_arena, borrowed_arena);
        const size_t cap = static_cast<size_t>(std::min(num_rows, kLogUpSourceStripLeaves) >> 1U);
        src_bundle.init(src, mode, cap, reserve_bytes, ctx);
    }

    void build_slab(uint32_t first_layer, std::string_view stmt_id, IopGpuContext& ctx) {
        const double t0 = iop_profile_enabled() ? iop_now_ms() : 0.0;
        setup_phase_a_slab_ptrs();
        check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset gkr_tree d_pole");
        build_logup_layers(src_bundle, ell - slab_max_layer, first_layer, d_slab_p, d_slab_q, ctx);
        check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream), "copy gkr_tree pole");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree build");
        if (iop_profile_enabled()) prof_build_ms += iop_now_ms() - t0;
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
        const uint32_t S = active_is_msb_pair_d0
                               ? choose_phase_b_S_msb_d0(k, arena_bytes)
                               : choose_phase_b_S(ell, k, src_bundle.is_unit_p, arena_bytes, src_bundle.any_streamed);
        const size_t half_k = size_t(1) << k;
        const size_t cap_cur = std::max<size_t>(1, half_k >> S);
        const size_t cap_nxt = std::max<size_t>(1, half_k >> (S + 1U));
        const size_t strip_cap = active_is_msb_pair_d0
                                     ? 0ULL
                                     : phase_b_strip_cap(k, leaf_depth, S, src_bundle.any_streamed);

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

        if (active_is_msb_pair_d0) {
            d_cur_p0 = d_cur_p1 = d_cur_q1 = nullptr;
            d_nxt_p0 = d_nxt_p1 = d_nxt_q1 = nullptr;
            d_strip_p0 = d_strip_q0 = d_strip_p1 = d_strip_q1 = nullptr;
            d_cur_q0 = carve(cap_cur);
            d_nxt_q0 = carve(cap_nxt);
        } else if (active_is_unit_p) {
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

    void finish_eval_c2_or_3(bool use_c2,
                             uint32_t r,
                             ExtField base_w,
                             bool add_base,
                             const ExtField* h_out,
                             std::array<ExtField, 3>& evals_out) const noexcept {
        if (use_c2) {
            const ExtField f0 = add_base ? (h_out[0] + base_w) : h_out[0];
            const ExtField c2 = h_out[1];
            const ExtField f1 = f0 + (cur_claim - f0) * cur_tau_host[r].inv();
            const ExtField f2 = (f1 + f1) - f0 + (c2 + c2);
            evals_out = {f0, f1, f2};
        } else if (add_base) {
            evals_out = {h_out[0] + base_w, h_out[1] + base_w, h_out[2] + base_w};
        } else {
            evals_out = {h_out[0], h_out[1], h_out[2]};
        }
    }

    void eval_ptrs_accum(const ExtField* p0_ptr,
                         const ExtField* q0_ptr,
                         const ExtField* p1_ptr,
                         const ExtField* q1_ptr,
                         const ExtField* d_elo,
                         const ExtField* d_ehi,
                         size_t n_lo,
                         size_t n_hi,
                         uint32_t log2_n_lo,
                         ExtField lambda_k,
                         bool use_c2) {
        auto& ctx = iop_ctx();
        const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
        if (active_is_unit_p) {
            if (use_c2) {
                logup_gkr_round_evals_unit_p_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, ctx.d_bout);
            } else {
                logup_gkr_round_evals_unit_p_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, ctx.d_bout);
            }
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            if (use_c2) {
                logup_gkr_round_evals_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len,
                    tg.num_tasks, lambda_k, ctx.d_bout);
            } else {
                logup_gkr_round_evals_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len,
                    tg.num_tasks, lambda_k, ctx.d_bout);
            }
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_kernel");
        }
        jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_acc3);
        check_cuda(cudaGetLastError(), "gkr_tree eval_ptrs accum3");
    }

    void eval_ptrs(uint32_t r,
                   const ExtField* p0_ptr,
                   const ExtField* q0_ptr,
                   const ExtField* p1_ptr,
                   const ExtField* q1_ptr,
                   const ExtField* d_elo,
                   const ExtField* d_ehi,
                   size_t n_lo,
                   size_t n_hi,
                   uint32_t log2_n_lo,
                   ExtField lambda_k,
                   bool use_c2,
                   std::array<ExtField, 3>& evals_out) {
        auto& ctx = iop_ctx();
        const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
        ExtField* out = tg.num_blocks == 1U ? ctx.d_out4 : ctx.d_bout;

        if (pending_fold) {
            ARCHZKP_CHECK(pending_fold_out_len == 2ULL * n_lo * n_hi);
            if (pending_fold_from_slab) {
                if (use_c2) {
                    logup_gkr_fold_eval_4_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        slab_p0, slab_q0, slab_p1, slab_q1, pending_fold_gamma,
                        d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                } else {
                    logup_gkr_fold_eval_4_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        slab_p0, slab_q0, slab_p1, slab_q1, pending_fold_gamma,
                        d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                }
                check_cuda(cudaGetLastError(), "gkr_tree fold_eval_4_slab");
            } else if (active_is_msb_pair_d0) {
                if (use_c2) {
                    logup_gkr_fold_eval_1_msb_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        d_cur_q0, pending_fold_gamma, d_nxt_q0,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        lambda_k, msb_c_aff, msb_pair_scale, out);
                } else {
                    logup_gkr_fold_eval_1_msb_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        d_cur_q0, pending_fold_gamma, d_nxt_q0,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        lambda_k, msb_c_aff, msb_pair_scale, out);
                }
                check_cuda(cudaGetLastError(), "gkr_tree fold_eval_1_msb");
                std::swap(d_cur_q0, d_nxt_q0);
            } else if (active_is_unit_p) {
                if (use_c2) {
                    logup_gkr_fold_eval_2_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        d_cur_q0, d_cur_q1, pending_fold_gamma, d_nxt_q0, d_nxt_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                } else {
                    logup_gkr_fold_eval_2_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        d_cur_q0, d_cur_q1, pending_fold_gamma, d_nxt_q0, d_nxt_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                }
                check_cuda(cudaGetLastError(), "gkr_tree fold_eval_2");
                std::swap(d_cur_q0, d_nxt_q0);
                std::swap(d_cur_q1, d_nxt_q1);
            } else {
                if (use_c2) {
                    logup_gkr_fold_eval_4_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1, pending_fold_gamma,
                        d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                } else {
                    logup_gkr_fold_eval_4_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1, pending_fold_gamma,
                        d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1,
                        d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
                }
                check_cuda(cudaGetLastError(), "gkr_tree fold_eval_4");
                std::swap(d_cur_p0, d_nxt_p0);
                std::swap(d_cur_q0, d_nxt_q0);
                std::swap(d_cur_p1, d_nxt_p1);
                std::swap(d_cur_q1, d_nxt_q1);
            }
            pending_fold = false;
            pending_fold_from_slab = false;
        } else if (active_is_msb_pair_d0) {
            if (use_c2) {
                logup_gkr_round_evals_msb_pair_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, msb_c_aff, msb_pair_scale, out);
            } else {
                logup_gkr_round_evals_msb_pair_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, msb_c_aff, msb_pair_scale, out);
            }
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_msb_pair_kernel");
        } else if (active_is_unit_p) {
            if (use_c2) {
                logup_gkr_round_evals_unit_p_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, out);
            } else {
                logup_gkr_round_evals_unit_p_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    q0_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                    lambda_k, out);
            }
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_unit_p_kernel");
        } else {
            if (use_c2) {
                logup_gkr_round_evals_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len,
                    tg.num_tasks, lambda_k, out);
            } else {
                logup_gkr_round_evals_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len,
                    tg.num_tasks, lambda_k, out);
            }
            check_cuda(cudaGetLastError(), "gkr_tree round_evals_kernel");
        }

        if (tg.num_blocks > 1U) {
            reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
            check_cuda(cudaGetLastError(), "gkr_tree reduce3");
        }
        check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr_tree out3");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr_tree eval");
        finish_eval_c2_or_3(use_c2, r, ExtField::zero(), false, ctx.h_scalar_out, evals_out);
    }

    // Unified evaluator shared by BOTH eval_layer_round and eval_layer_round_gpu_eq!
    void eval_layer_round_impl(uint32_t r,
                               const ExtField* d_elo,
                               const ExtField* d_ehi,
                               size_t n_lo,
                               size_t n_hi,
                               ExtField lambda_k,
                               ExtField eq_sum_w,
                               bool allow_c2,
                               std::array<ExtField, 3>& evals_out) {
        const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
        auto& ctx = iop_ctx();
        const uint32_t log2_n_lo = log2_exact_u64(n_lo);
        const size_t half = n_lo * n_hi;
        const bool use_c2 = allow_c2 && has_cur_claim && (cur_claim_round == r) &&
                            (r < cur_tau_host.size()) && !cur_tau_host[r].is_zero();

        // Fast path 1: Fused bottom-layer Round 0 directly from Fp (eq_hi-factored, 0 Ext*Ext in inner loop!)
        if (r == 0U && active_is_phase_b && active_leaf_depth == 0U && active_is_unit_fp) {
            const ExtField c0 = src_bundle.two_gamma + lambda_k * src_bundle.gamma2;
            const ExtField base_w = c0 * eq_sum_w;
            ExtField c1 = lambda_k * src_bundle.gamma;
            c1.c0 += Fp::one();
            const ExtField c2 = lambda_k;
            const uint64_t half_elems = num_rows >> 1;

            if (!src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, cur_len, ctx);
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, half, d_elo, d_ehi,
                    tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, c1, c2, ctx.d_bout);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_eval_unit_fp_kernel");
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr unit_fp eval");
                evals_out = {ctx.h_scalar_out[0] + base_w, ctx.h_scalar_out[1] + base_w, ctx.h_scalar_out[2] + base_w};
                if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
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
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, hi_take, log2_n_lo, IopGpuContext::kMaxReduceBlocks);

                check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr fp_r0 wait h2d");
                logup_gkr_bottom_r0_eval_unit_fp_kernel<<<tg.num_blocks, 256, 0, ctx.stream>>>(
                    prep[cur].val_devs[0], half_elems, elem_off, strip_pairs, d_elo, d_ehi + hi_off,
                    tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, c1, c2, ctx.d_bout);
                check_cuda(cudaGetLastError(), "gkr stream bottom_r0_eval_unit_fp");
                check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr fp_r0 rec comp");
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_acc3);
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
            evals_out = {ctx.h_scalar_out[0] + base_w, ctx.h_scalar_out[1] + base_w, ctx.h_scalar_out[2] + base_w};
            if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
            return;
        }

        // Fast path 1b: Fused d0 (r >= 1), d1 (r >= 0), d2 (r >= 0), d3 (r >= 0) directly from resident/compact Fp!
        if (active_is_phase_b && r < active_stream_rounds && !bottom_cached_in_strip && !src_bundle.any_streamed) {
            if (active_leaf_depth == 0U && active_is_unit_fp && r >= 1U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                const ExtField c0 = src_bundle.two_gamma + lambda_k * src_bundle.gamma2;
                const ExtField base_w = c0 * eq_sum_w;
                const uint64_t half_elems = num_rows >> 1;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, cur_len, ctx);
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                if (use_c2) {
                    logup_gkr_bottom_fold_eval_multi_unit_fp_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        dev0, half_elems, r, ctx.d_fold_w, d_elo, d_ehi,
                        tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        src_bundle.gamma, lambda_k, c0, ctx.d_bout);
                } else {
                    logup_gkr_bottom_fold_eval_multi_unit_fp_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                        dev0, half_elems, r, ctx.d_fold_w, d_elo, d_ehi,
                        tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        src_bundle.gamma, lambda_k, c0, ctx.d_bout);
                }
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_fold_eval_multi_unit_fp_kernel");
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr bottom_multi_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr bottom_multi_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr bottom_multi_unit_fp eval");
                finish_eval_c2_or_3(use_c2, r, base_w, true, ctx.h_scalar_out, evals_out);
                if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
            if (active_leaf_depth == 1U && src_bundle.is_unit_fp_fast) {
                const uint64_t half_k = 1ULL << active_k;
                const ExtField c_zero = src_bundle.gamma_pows.four_g3 + lambda_k * src_bundle.gamma_pows.g4;
                const ExtField base_w = c_zero * eq_sum_w;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, cur_len, ctx);
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                const bool eff_c2 = (r >= 1U) && use_c2;
                if (r == 0U) {
                    static std::atomic<bool> s_d1_r0_carveout{false};
                    set_iop_smem_carveout_once(s_d1_r0_carveout, logup_gkr_d1_eval_r0_unit_fp_kernel, 100);
                    logup_gkr_d1_eval_r0_unit_fp_kernel<<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        dev0, half_k, d_elo, d_ehi,
                        tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        src_bundle.gamma_pows, lambda_k, ctx.d_bout);
                    check_cuda(cudaGetLastError(), "logup_gkr_d1_eval_r0_unit_fp_kernel");
                } else {
                    ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                    if (eff_c2) {
                        logup_gkr_d1_fold_eval_multi_unit_fp_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            src_bundle.gamma_pows, lambda_k, c_zero, ctx.d_bout);
                    } else {
                        logup_gkr_d1_fold_eval_multi_unit_fp_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            src_bundle.gamma_pows, lambda_k, c_zero, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "logup_gkr_d1_fold_eval_multi_unit_fp_kernel");
                }
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr d1_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr d1_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr d1_unit_fp eval");
                finish_eval_c2_or_3(eff_c2, r, base_w, true, ctx.h_scalar_out, evals_out);
                if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
            if (active_leaf_depth == 2U && src_bundle.is_unit_fp_fast) {
                const uint64_t half_k = 1ULL << active_k;
                const auto& gp = src_bundle.gamma_pows;
                const ExtField c_zero = (gp.four_g3 + gp.four_g3 + lambda_k * gp.g4) * gp.g4;
                const ExtField base_w = c_zero * eq_sum_w;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, cur_len, ctx);
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                const bool eff_c2 = (r >= 1U) && use_c2;
                if (r == 0U) {
                    static std::atomic<bool> s_d2_r0_carveout{false};
                    set_iop_smem_carveout_once(s_d2_r0_carveout, logup_gkr_d2_eval_r0_unit_fp_kernel, 100);
                    logup_gkr_d2_eval_r0_unit_fp_kernel<<<tg.num_blocks, 64, 0, ctx.stream>>>(
                        dev0, half_k, d_elo, d_ehi,
                        tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        gp, lambda_k, ctx.d_bout);
                    check_cuda(cudaGetLastError(), "logup_gkr_d2_eval_r0_unit_fp_kernel");
                } else {
                    ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                    if (eff_c2) {
                        logup_gkr_d2_fold_eval_multi_unit_fp_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            gp, lambda_k, c_zero, ctx.d_bout);
                    } else {
                        logup_gkr_d2_fold_eval_multi_unit_fp_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            gp, lambda_k, c_zero, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "logup_gkr_d2_fold_eval_multi_unit_fp_kernel");
                }
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr d2_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr d2_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr d2_unit_fp eval");
                finish_eval_c2_or_3(eff_c2, r, base_w, true, ctx.h_scalar_out, evals_out);
                if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
            if (active_leaf_depth == 3U && src_bundle.is_unit_fp_fast) {
                const uint64_t half_k = 1ULL << active_k;
                const auto& gp = src_bundle.gamma_pows;
                const ExtField g8 = gp.g4 * gp.g4;
                const ExtField g7 = gp.g4 * gp.g3;
                const ExtField c_zero = (g7 * Fp::from_raw_unchecked(16ULL) + lambda_k * g8) * g8;
                const ExtField base_w = c_zero * eq_sum_w;
                const GpuLogUpColDev dev0 = src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, cur_len, ctx);
                const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, n_hi, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                const bool eff_c2 = (r >= 1U) && use_c2;
                if (r == 0U) {
                    logup_gkr_d3_eval_r0_unit_fp_kernel<<<tg.num_blocks, 128, 0, ctx.stream>>>(
                        dev0, half_k, d_elo, d_ehi,
                        tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                        gp, lambda_k, c_zero, ctx.d_bout);
                    check_cuda(cudaGetLastError(), "logup_gkr_d3_eval_r0_unit_fp_kernel");
                } else {
                    ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
                    if (eff_c2) {
                        static std::atomic<bool> s_d3_c2_carveout{false};
                        set_iop_smem_carveout_once(s_d3_c2_carveout, logup_gkr_d3_fold_eval_multi_unit_fp_kernel<true>, 100);
                        logup_gkr_d3_fold_eval_multi_unit_fp_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            gp, lambda_k, c_zero, ctx.d_bout);
                    } else {
                        static std::atomic<bool> s_d3_noc2_carveout{false};
                        set_iop_smem_carveout_once(s_d3_noc2_carveout, logup_gkr_d3_fold_eval_multi_unit_fp_kernel<false>, 100);
                        logup_gkr_d3_fold_eval_multi_unit_fp_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                            dev0, half_k, r, ctx.d_fold_w, d_elo, d_ehi,
                            tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                            gp, lambda_k, c_zero, ctx.d_bout);
                    }
                    check_cuda(cudaGetLastError(), "logup_gkr_d3_fold_eval_multi_unit_fp_kernel");
                }
                reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
                check_cuda(cudaGetLastError(), "gkr d3_unit_fp reduce3");
                check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, ctx.stream),
                           "memcpy gkr d3_unit_fp out3");
                check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr d3_unit_fp eval");
                finish_eval_c2_or_3(eff_c2, r, base_w, true, ctx.h_scalar_out, evals_out);
                if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
        }

        // Fast path 2: Streamed Phase-B rounds r in [0 .. active_stream_rounds - 1]
        if (active_is_phase_b && r < active_stream_rounds && !bottom_cached_in_strip) {
            const size_t strip_pairs_cap = active_strip_elems >> (r + 1U);
            ARCHZKP_CHECK(strip_pairs_cap >= 1ULL && n_lo <= strip_pairs_cap);
            const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
            const size_t num_strips = (n_hi + hi_cap - 1ULL) / hi_cap;
            if (r >= 1U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(saved_gammas.data(), r));
            }
            check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset gkr phase_b acc3");

            auto launch_strip_eval_accum = [&](size_t hi_off, size_t hi_take) {
                if (r == 0U) {
                    eval_ptrs_accum(d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1,
                                    d_elo, d_ehi + hi_off, n_lo, hi_take, log2_n_lo, lambda_k, false);
                } else {
                    const EqHiTaskGrid tg = make_eq_hi_task_grid(n_lo, hi_take, log2_n_lo, IopGpuContext::kMaxReduceBlocks);
                    if (active_is_unit_p) {
                        if (use_c2) {
                            logup_gkr_fold_eval_multi2_kernel<true><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                                d_strip_q0, d_strip_q1, d_elo, d_ehi + hi_off,
                                tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                                r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        } else {
                            logup_gkr_fold_eval_multi2_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
                                d_strip_q0, d_strip_q1, d_elo, d_ehi + hi_off,
                                tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                                r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        }
                        check_cuda(cudaGetLastError(), "gkr_tree fold_eval_multi2");
                    } else {
                        if (use_c2) {
                            logup_gkr_fold_eval_multi4_kernel<true><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                                d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, d_elo, d_ehi + hi_off,
                                tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                                r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        } else {
                            logup_gkr_fold_eval_multi4_kernel<false><<<tg.num_blocks, 128, 0, ctx.stream>>>(
                                d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1, d_elo, d_ehi + hi_off,
                                tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks,
                                r, ctx.d_fold_w, lambda_k, ctx.d_bout);
                        }
                        check_cuda(cudaGetLastError(), "gkr_tree fold_eval_multi4");
                    }
                    jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_acc3);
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
                    launch_strip_eval_accum(hi_off, hi_take);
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

                    check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "gkr pb wait h2d");
                    materialize_phase_b_strip_prepared(prep[cur], ctx);
                    check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "gkr pb rec comp");
                    launch_strip_eval_accum(hi_off, hi_take);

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
            finish_eval_c2_or_3((r >= 1U) && use_c2, r, ExtField::zero(), false, ctx.h_scalar_out, evals_out);
            if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
            return;
        }

        // Resident Phase-A (r == 0 in slab, r >= 1 in d_cur / fused pending_fold) or Phase-B (r >= S)
        const bool use_r0_src = (r == 0U);
        const ExtField* p0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p0 : slab_p0) : d_cur_p0;
        const ExtField* q0_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q0 : slab_q0) : d_cur_q0;
        const ExtField* p1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_p1 : slab_p1) : d_cur_p1;
        const ExtField* q1_ptr = use_r0_src ? (active_is_phase_b ? d_strip_q1 : slab_q1) : d_cur_q1;
        eval_ptrs(r, p0_ptr, q0_ptr, p1_ptr, q1_ptr, d_elo, d_ehi, n_lo, n_hi, log2_n_lo, lambda_k, use_c2, evals_out);
        if (iop_profile_enabled()) prof_add_layer_ms(iop_now_ms() - t0_prof);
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
    const uint32_t ell = log2_exact_u64(src.num_rows);
    const bool is_unit_p = src.p_is_const_one && !src.negate_p;
    const uint64_t eff_budget = arena_budget + kLogUpTreeHeadroom;
    // Wave-2 cost-optimal rb selection: for large resident unit_fp_fast trees (LU[9] ell >= 29),
    // rb=2 (12 GiB arena + monic zero-ExtMul d1/d2) cuts BOTH VRAM (2-4x) AND total ExtMul work vs rb=0/1!
    if (ell >= 29U && is_unit_p && src.val_cols.size() == 1U && src.val_cols[0].is_fp && !source.uses_strips) {
        const uint32_t max_r = std::min(kMaxRebuilt, ell - 2U);
        constexpr std::array<uint32_t, 6> kPrefOrder = {2U, 3U, 4U, 5U, 1U, 0U};
        for (uint32_t rb : kPrefOrder) {
            if (rb <= max_r && estimate_vram_bytes(ell, is_unit_p, rb) <= eff_budget) {
                return rb;
            }
        }
        return UINT32_MAX;
    }
    return select_rebuilt(ell, is_unit_p, eff_budget);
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
    impl_->flush_pending_fold();
    impl_->tau_guard.reset();
    impl_->has_tau = false;
    impl_->cur_tau_host.clear();
    impl_->has_cur_claim = false;
    impl_->cur_claim_round = UINT32_MAX;
    impl_->last_eval_round = UINT32_MAX;
    impl_->last_eval_used_gpu_eq = false;
    impl_->active_is_msb_pair_d0 = false;
    impl_->msb_pair_scale = Fp::zero();
    impl_->msb_c_aff = ExtField::zero();

    if (impl_->deferred_source && k >= impl_->slab_max_layer) {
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
        if (is_bottom && impl_->active_is_unit_fp && !impl_->src_bundle.any_streamed) {
            const GpuLogUpColDev chk =
                impl_->src_bundle.val_holders[0].prepare_strip(impl_->num_rows >> 1, 0ULL, half, ctx);
            if (chk.is_fast_msb_pair != 0U) {
                impl_->active_is_msb_pair_d0 = true;
                impl_->msb_pair_scale = chk.pair_scale;
                impl_->msb_c_aff = impl_->src_bundle.gamma * (Fp::one() - chk.pair_scale);
                impl_->prof_saw_msb_d0 = true;
            }
        }
        impl_->setup_phase_b_layer_ptrs(k);

        const bool fused_unit_fp =
            impl_->src_bundle.is_unit_fp_fast && !impl_->src_bundle.any_streamed && impl_->active_leaf_depth <= 3U;
        if (impl_->active_stream_rounds == 1U &&
            !(is_bottom && impl_->active_is_unit_fp) &&
            !fused_unit_fp &&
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
    ScopedTauInUseGuard tau_guard(ctx);
    ctx.ensure_tau_cap(k);
    check_cuda(cudaMemcpyAsync(ctx.d_tau, r_cur.data(), k * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_tau");
    impl_->tau_guard = std::move(tau_guard);
    impl_->has_tau = true;
    impl_->cur_tau_host.assign(r_cur.begin(), r_cur.end());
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

    ScopedAuxInUseGuard aux_guard(ctx);
    ctx.ensure_eq_bufs(n_lo, n_hi);
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), n_lo * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), n_hi * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_tree d_eq_hi");

    ExtField sum_lo = ExtField::zero();
    for (const ExtField& v : eq_lo) sum_lo += v;
    ExtField sum_hi = ExtField::zero();
    for (const ExtField& v : eq_hi) sum_hi += v;
    impl_->last_eval_used_gpu_eq = false;
    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, sum_lo * sum_hi, false, evals_out);
}

void CudaLogUpGkrTree::eval_layer_round_gpu_eq(uint32_t r,
                                               ExtField lambda_k,
                                               std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k && impl_->has_tau);
    auto& ctx = iop_ctx();
    const uint32_t rem = impl_->active_k - 1U - r;
    const bool tiny_strip = impl_->active_is_phase_b && r < impl_->active_stream_rounds &&
                            !impl_->bottom_cached_in_strip &&
                            (impl_->active_strip_elems > 0ULL) &&
                            ((impl_->active_strip_elems >> (r + 1U)) < 256ULL);
    const uint32_t m_lo = tiny_strip ? (rem / 2U) : ((rem <= 8U) ? rem : std::max<uint32_t>(8U, rem / 2U));
    const uint32_t m_hi = rem - m_lo;
    const size_t n_lo = size_t(1) << m_lo;
    const size_t n_hi = size_t(1) << m_hi;

    ScopedAuxInUseGuard aux_guard(ctx);
    ctx.ensure_eq_bufs(n_lo, n_hi);
    launch_build_split_eq_pair(ctx.d_tau + (r + 1U), m_lo, m_hi, ctx.d_eq_lo, ctx.d_eq_hi, ctx.stream);

    impl_->eval_layer_round_impl(r, ctx.d_eq_lo, ctx.d_eq_hi, n_lo, n_hi, lambda_k, ExtField::one(), true, evals_out);
    impl_->last_evals = evals_out;
    impl_->last_eval_round = r;
    impl_->last_eval_used_gpu_eq = true;
}

void CudaLogUpGkrTree::fold_layer_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->active_k);
    const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
    auto& ctx = iop_ctx();
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);

    // Update exact (f0, c2) claim for round r + 1 whenever round r used eval_layer_round_gpu_eq.
    if (impl_->last_eval_used_gpu_eq && impl_->last_eval_round == r) {
        impl_->cur_claim = eval_quad_at_gamma(impl_->last_evals, gamma_r);
        impl_->cur_claim_round = r + 1U;
        impl_->has_cur_claim = true;
    } else {
        impl_->has_cur_claim = false;
    }

    impl_->flush_pending_fold();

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
            ExtField* q1_dst = impl_->active_is_msb_pair_d0 ? nullptr : impl_->d_cur_q1;
            if (!impl_->src_bundle.any_streamed) {
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, 0ULL, nh, impl_->src_bundle.gamma, gamma_r, impl_->d_cur_q0, q1_dst);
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
            if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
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
            if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
            return;
        }

        // Fused zero-strip-traffic multi-round fold for resident/compact unit_fp at leaf_depth 0 (S>=2), 1, 2, 3!
        if (!impl_->src_bundle.any_streamed) {
            if (impl_->active_leaf_depth == 0U && impl_->active_is_unit_fp && S >= 2U) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
                const uint64_t half_elems = impl_->num_rows >> 1;
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_elems, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                ExtField* q1_dst = impl_->active_is_msb_pair_d0 ? nullptr : impl_->d_cur_q1;
                logup_gkr_bottom_fold_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_elems, nh, S, ctx.d_fold_w, impl_->src_bundle.gamma,
                    impl_->d_cur_q0, q1_dst);
                check_cuda(cudaGetLastError(), "logup_gkr_bottom_fold_multi_unit_fp_kernel");
                impl_->cur_len = nh;
                impl_->cur_in_slab_or_strip = false;
                if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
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
                if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
            if (impl_->active_leaf_depth == 2U && impl_->src_bundle.is_unit_fp_fast) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
                const uint64_t half_k = 1ULL << impl_->active_k;
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_d2_fold_multi_unit_fp_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    dev0, half_k, nh, S, ctx.d_fold_w, impl_->src_bundle.gamma_pows,
                    impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_d2_fold_multi_unit_fp_kernel");
                impl_->cur_len = nh;
                impl_->cur_in_slab_or_strip = false;
                if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
                return;
            }
            if (impl_->active_leaf_depth == 3U && impl_->src_bundle.is_unit_fp_fast) {
                ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), S));
                const uint64_t half_k = 1ULL << impl_->active_k;
                const GpuLogUpColDev dev0 =
                    impl_->src_bundle.val_holders[0].prepare_strip(half_k, 0ULL, impl_->cur_len, ctx);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 127ULL) / 128ULL, 65535ULL));
                logup_gkr_d3_fold_multi_unit_fp_kernel<<<blocks, 128, 0, ctx.stream>>>(
                    dev0, half_k, nh, S, ctx.d_fold_w, impl_->src_bundle.gamma_pows,
                    impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
                check_cuda(cudaGetLastError(), "logup_gkr_d3_fold_multi_unit_fp_kernel");
                impl_->cur_len = nh;
                impl_->cur_in_slab_or_strip = false;
                if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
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
        if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
        return;
    }

    // Wave-2 Deferred Resident Fold: fuse fold(r) + write nxt + eval(r+1) when staying on GPU for another round!
    if (r + 1U < impl_->active_k && nh >= 2ULL) {
        impl_->pending_fold = true;
        impl_->pending_fold_from_slab = (r == 0U && !impl_->active_is_phase_b);
        impl_->pending_fold_gamma = gamma_r;
        impl_->pending_fold_out_len = nh;
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        return;
    }

    // Final round (nh == 1): execute fold immediately.
    if (r == 0U && !impl_->active_is_phase_b) {
        logup_gkr_fold4_kernel<<<1, 256, 0, ctx.stream>>>(
            impl_->slab_p0, impl_->slab_q0, impl_->slab_p1, impl_->slab_q1,
            nh, gamma_r, impl_->d_cur_p0, impl_->d_cur_q0, impl_->d_cur_p1, impl_->d_cur_q1);
        check_cuda(cudaGetLastError(), "gkr_tree phase_a r0 fold4");
        impl_->cur_len = nh;
        impl_->cur_in_slab_or_strip = false;
        if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
        return;
    }

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    if (impl_->active_is_msb_pair_d0) {
        fold_mle_ext_kernel<<<blocks, 256, 0, ctx.stream>>>(
            impl_->d_cur_q0, nh, gamma_r, impl_->d_nxt_q0);
        check_cuda(cudaGetLastError(), "gkr_tree fold1_msb_kernel");
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
    } else if (impl_->active_is_unit_p) {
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
    if (iop_profile_enabled()) impl_->prof_add_layer_ms(iop_now_ms() - t0_prof);
}

void CudaLogUpGkrTree::download_active_layer(std::vector<ExtField>& p0_out,
                                             std::vector<ExtField>& q0_out,
                                             std::vector<ExtField>& p1_out,
                                             std::vector<ExtField>& q1_out) {
    impl_->flush_pending_fold();
    auto& ctx = iop_ctx();
    const size_t n = impl_->cur_len;
    ARCHZKP_CHECK(n >= 1 && !impl_->cur_in_slab_or_strip);
    q0_out.resize(n);
    q1_out.resize(n);
    if (impl_->active_is_msb_pair_d0) {
        p0_out.assign(n, ExtField::one());
        p1_out.assign(n, ExtField::one());
        check_cuda(cudaMemcpyAsync(q0_out.data(), impl_->d_cur_q0, n * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy gkr dl q0 msb");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync gkr download_active_layer msb");
        for (size_t i = 0ULL; i < n; ++i) {
            q1_out[i] = impl_->msb_c_aff + q0_out[i] * impl_->msb_pair_scale;
        }
        return;
    }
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
    impl_->flush_pending_fold();
    ARCHZKP_CHECK(impl_->cur_len == 1 && !impl_->cur_in_slab_or_strip);
    auto& ctx = iop_ctx();
    if (impl_->active_is_msb_pair_d0) {
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q0 msb");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin msb");
        const ExtField q0_end = ctx.h_scalar_out[1];
        const ExtField q1_end = impl_->msb_c_aff + q0_end * impl_->msb_pair_scale;
        impl_->tau_guard.reset();
        impl_->has_tau = false;
        return {ExtField::one(), q0_end, ExtField::one(), q1_end};
    }
    if (impl_->active_is_unit_p) {
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->d_cur_q0, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q0");
        check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[3], impl_->d_cur_q1, sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "memcpy fin q1");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync fin unit_p");
        impl_->tau_guard.reset();
        impl_->has_tau = false;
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
    impl_->tau_guard.reset();
    impl_->has_tau = false;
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

    ScopedAuxInUseGuard aux_guard(ctx);
    ctx.ensure_eq_bufs(eq_lo.size(), eq_hi.size());
    check_cuda(cudaMemcpyAsync(ctx.d_eq_lo, eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_lo");
    check_cuda(cudaMemcpyAsync(ctx.d_eq_hi, eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                               cudaMemcpyHostToDevice, ctx.stream),
               "memcpy gkr_sess eq_hi");

    const EqHiTaskGrid tg = make_eq_hi_task_grid(eq_lo.size(), eq_hi.size(), log2_n_lo, IopGpuContext::kMaxReduceBlocks);
    ExtField* out = tg.num_blocks == 1U ? ctx.d_out4 : ctx.d_bout;
    logup_gkr_round_evals_kernel<false><<<tg.num_blocks, 256, 0, ctx.stream>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        ctx.d_eq_lo, ctx.d_eq_hi, tg.log2_n_lo, tg.log2_chunks, tg.chunk_len, tg.num_tasks, lambda_k, out);
    check_cuda(cudaGetLastError(), "gkr_sess round_evals_kernel");
    if (tg.num_blocks > 1U) {
        reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, tg.num_blocks, ctx.d_out4);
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
    size_t max_eq_lo = 0ULL;
    size_t max_eq_hi = 0ULL;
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
        max_eq_lo = std::max(max_eq_lo, inp.eq_lo.size());
        max_eq_hi = std::max(max_eq_hi, inp.eq_hi.size());
        any_idx2 = any_idx2 || has_idx2;
    }
    if (total_n == 0ULL) return true;

    const size_t alloc_chunk = std::min<size_t>(max_n, 1ULL << (compact1.empty() ? 24U : 22U));

    const uint64_t free_vram = cuda_iop_effective_free_vram_bytes();
    const uint64_t slot_work_bytes = static_cast<uint64_t>(alloc_chunk) * sizeof(Fp) * (any_idx2 ? 2ULL : 1ULL);
    const uint64_t work_reserve = slot_work_bytes + (256ULL << 20);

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
    const uint64_t base_table_bytes = use_l2_carry ? l2_total_bytes : (table_size * sizeof(ExtField));
    const bool use_double_buf = (max_n > alloc_chunk) && (free_vram >= base_table_bytes + 2ULL * slot_work_bytes + (256ULL << 20));
    const uint64_t planned_bytes =
        base_table_bytes + (use_double_buf ? 2ULL : 1ULL) * slot_work_bytes + (256ULL << 20);
    if (!ctx.arena_in_use && ctx.d_arena != nullptr &&
        static_cast<uint64_t>(cuda_query_free_vram_bytes()) < planned_bytes) {
        ctx.release_idle_arena();
    }

    ScopedAuxInUseGuard aux_guard(ctx);
    ctx.ensure_eq_bufs(max_eq_lo, max_eq_hi);
    DeviceBuf<Fp> d_idx1[2];
    DeviceBuf<Fp> d_idx2[2];
    std::vector<ExtField> h_eq_scaled;
    auto load_on = [&](Fp* dst, std::span<const Fp> dense, std::span<const CompactFpRange> compact,
                       size_t i, size_t off, size_t take, cudaStream_t target_stream) -> bool {
        if (!compact.empty() && compact[i].source != nullptr) {
            ARCHZKP_CHECK(compact[i].row_elems == 0);
            if (!cuda_decode_compact_fp_range(*compact[i].source, compact[i].elem_offset + off,
                                              take, dst, target_stream)) {
                return false;
            }
        } else {
            ctx.upload_host_to_dev_on_stream(dst, dense.data() + off, take * sizeof(Fp), target_stream, false);
        }
        return true;
    };

    auto run_streamed_chunks = [&](size_t i, size_t n, bool has_idx2, const Fp* c1, const Fp* c2,
                                   const GpuLogUpStarPushInput& inp, auto&& launch_chunk) -> bool {
        const bool need_d1 = (c1 == nullptr);
        const bool need_d2 = has_idx2 && (c2 == nullptr);
        const bool dbl = use_double_buf && (n > alloc_chunk) && (need_d1 || need_d2);
        if (need_d1) {
            d_idx1[0].ensure(alloc_chunk, "malloc lu_star d_idx1_0");
            if (dbl) d_idx1[1].ensure(alloc_chunk, "malloc lu_star d_idx1_1");
        }
        if (need_d2) {
            d_idx2[0].ensure(alloc_chunk, "malloc lu_star d_idx2_0");
            if (dbl) d_idx2[1].ensure(alloc_chunk, "malloc lu_star d_idx2_1");
        }
        if (!dbl) {
            for (size_t off = 0ULL; off < n; off += alloc_chunk) {
                const size_t take = std::min(alloc_chunk, n - off);
                const Fp* p1 = need_d1 ? d_idx1[0].get() : (c1 + off);
                if (need_d1 && !load_on(d_idx1[0].get(), inp.idx1_fp, compact1, i, off, take, ctx.stream)) {
                    return false;
                }
                const Fp* p2 = nullptr;
                if (has_idx2) {
                    p2 = need_d2 ? d_idx2[0].get() : (c2 + off);
                    if (need_d2 && !load_on(d_idx2[0].get(), inp.idx2_fp, compact2, i, off, take, ctx.stream)) {
                        return false;
                    }
                }
                launch_chunk(p1, p2, off, take);
            }
            return true;
        }

        check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "lu_star init comp0");
        check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "lu_star init comp1");
        auto prefetch = [&](size_t off, uint32_t slot) -> bool {
            const size_t take = std::min(alloc_chunk, n - off);
            check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "lu_star wait comp");
            if (need_d1 && !load_on(d_idx1[slot].get(), inp.idx1_fp, compact1, i, off, take, ctx.copy_stream)) {
                return false;
            }
            if (need_d2 && !load_on(d_idx2[slot].get(), inp.idx2_fp, compact2, i, off, take, ctx.copy_stream)) {
                return false;
            }
            check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "lu_star rec h2d");
            return true;
        };
        if (!prefetch(0ULL, 0U)) return false;
        uint32_t slot = 0U;
        for (size_t off = 0ULL; off < n; off += alloc_chunk) {
            const size_t take = std::min(alloc_chunk, n - off);
            check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[slot], 0U), "lu_star wait h2d");
            const Fp* p1 = need_d1 ? d_idx1[slot].get() : (c1 + off);
            const Fp* p2 = has_idx2 ? (need_d2 ? d_idx2[slot].get() : (c2 + off)) : nullptr;
            launch_chunk(p1, p2, off, take);
            check_cuda(cudaEventRecord(ctx.ev_comp_done[slot], ctx.stream), "lu_star rec comp");
            if (off + alloc_chunk < n) {
                if (!prefetch(off + alloc_chunk, slot ^ 1U)) return false;
            }
            slot ^= 1U;
        }
        return true;
    };

    if (use_l2_carry) {
        const size_t acc_elems = static_cast<size_t>(num_replicas) * table_size * 3ULL;
        DeviceBuf<unsigned long long> d_lo(acc_elems, "malloc lu_star d_lo");
        DeviceBuf<unsigned int> d_hi(acc_elems, "malloc lu_star d_hi");
        DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush_l2");
        DualStreamGuard guard{ctx};
        check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_star d_oob");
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
                const bool ok = run_streamed_chunks(
                    i, n, has_idx2, c1, c2, inp,
                    [&](const Fp* p1, const Fp* p2, size_t off, size_t take) {
                        const unsigned blocks =
                            static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
                        logup_star_pushforward_l2_kernel<<<blocks, 256, 0, ctx.stream>>>(
                            p1, inp.scale1, inp.shift, p2, inp.scale2,
                            ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                            static_cast<uint64_t>(table_size), replica_mask, d_lo.get(), d_hi.get(), ctx.d_pole);
                        check_cuda(cudaGetLastError(), "logup_star_pushforward_l2_kernel");
                    });
                if (!ok) return false;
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
        check_cuda(cudaStreamSynchronize(ctx.copy_stream), "sync lu_star l2_carry copy");
        ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star l2_carry");
        ctx.clear_stage_pending_for_stream(ctx.stream);
        guard.active = false;
        if (*ctx.h_pole_out != 0U) {
            throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
        }
        return true;
    }

    // Low-VRAM fallback: single-table atomic accumulation
    DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush");
    DualStreamGuard guard{ctx};
    check_cuda(cudaMemsetAsync(ctx.d_pole, 0, sizeof(uint32_t), ctx.stream), "memset lu_star d_oob");
    ctx.upload_host_to_dev(d_mpush.get(), m_push_inout.data(), table_size * sizeof(ExtField), false);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& inp = inputs[i];
        const size_t n = count(compact1, i, inp.idx1_fp);
        if (n == 0ULL) continue;
        const bool has_idx2 = count(compact2, i, inp.idx2_fp) != 0;
        const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
        const size_t lo_mask = inp.eq_lo.size() - 1ULL;

        ctx.upload_host_to_dev(ctx.d_eq_lo, inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), false);
        ctx.upload_host_to_dev(ctx.d_eq_hi, inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), false);

        const Fp* c1 = ctx.lookup_cached_dev_ptr(inp.idx1_fp.data(), inp.idx1_fp.size());
        const Fp* c2 = has_idx2 ? ctx.lookup_cached_dev_ptr(inp.idx2_fp.data(), inp.idx2_fp.size()) : nullptr;
        const bool ok = run_streamed_chunks(
            i, n, has_idx2, c1, c2, inp,
            [&](const Fp* p1, const Fp* p2, size_t off, size_t take) {
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
                logup_star_pushforward_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    p1, inp.scale1, inp.shift, p2, inp.scale2,
                    ctx.d_eq_lo, ctx.d_eq_hi, lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                    inp.beta, static_cast<uint64_t>(table_size), d_mpush.get(), ctx.d_pole);
                check_cuda(cudaGetLastError(), "logup_star_pushforward_kernel");
            });
        if (!ok) return false;
    }

    check_cuda(cudaMemcpyAsync(ctx.h_pole_out, ctx.d_pole, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H oob");
    check_cuda(cudaMemcpyAsync(m_push_inout.data(), d_mpush.get(),
                               table_size * sizeof(ExtField), cudaMemcpyDeviceToHost, ctx.stream),
               "memcpy lu_star D2H m_push");
    check_cuda(cudaStreamSynchronize(ctx.copy_stream), "sync lu_star atomic copy");
    ctx.clear_stage_pending_for_stream(ctx.copy_stream);
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync lu_star atomic");
    ctx.clear_stage_pending_for_stream(ctx.stream);
    guard.active = false;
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
    jagged_sc_eval_ext_ext_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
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
    static constexpr size_t kMinChunkElems = 1ULL << 18;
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
        uint32_t compact_stage_slots = 0U;  // 0=all-device, 1=single-buffered, 2=double-buffered async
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
            return std::min(host_bytes, chunk * max_width) + 15ULL * num_host_segments;
        }
    };

    std::span<const Fp> host_d_fp{};
    const CompactFpRowSource* compact_source = nullptr;
    // Keep the selected device allocations alive even if the source evicts them.
    std::vector<CompactFpRowSource::Segment> compact_segments;
    const Fp* dense_fp_ptr = nullptr;
    const uint8_t* compact_fp_ptr = nullptr;
    uint8_t compact_mode = 0U;
    uint32_t compact_stage_slots = 0U;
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

    // Saved host-side weight terms for per-chunk IMMA + exact residual decomposition.
    std::vector<GpuJaggedTerm1D> plan_terms_1d;
    std::vector<GpuJaggedTerm2D> plan_terms_2d;

    // Fused next-round evaluation cache (populated during fold_round when r + 1 < ell)
    uint32_t cached_eval_round = UINT32_MAX;
    bool cached_eval_on_host = false;
    bool cached_eval_is_c2 = false;
    std::array<ExtField, 3> cached_eval_host{};
    DeviceBuf<ExtField> d_cached_eval3;  // Session-private 72 B buffer (isolated from global ctx.d_acc3!)

    // Claim tracking for resident (f0, c2) SumCheck rounds (r >= stream_rounds)
    bool has_last_eval = false;
    uint32_t last_eval_round = UINT32_MAX;
    std::array<ExtField, 3> last_evals{};
    bool has_cur_claim = false;
    uint32_t cur_claim_round = UINT32_MAX;
    ExtField cur_claim = ExtField::zero();
    double prof_init_ms = 0.0;
    double prof_eval_stream_ms = 0.0;
    double prof_fold_stream_ms = 0.0;
    double prof_res_ms = 0.0;

    // Sweep-line partition metadata (100% L1-resident; replaces 768 MiB d_chunk_w!)
    uint32_t num_segs = 0U;
    DeviceBuf<GpuJaggedSeg> d_segs;
    DeviceBuf<uint32_t> d_seg_terms;
    DeviceBuf<GpuJaggedActiveTerm> d_terms;
    DeviceBuf<GpuJaggedSourceSeg> d_source_segs[2];
    DeviceBuf<uint8_t> d_compact_stage[2];
    std::vector<GpuJaggedSourceSeg> h_source_segs[2];

    // Small reusable GPU descriptors for IMMA + residual range sweeps (freed after streamed rounds).
    DeviceBuf<GpuJaggedImmaJob> d_imma_jobs;
    DeviceBuf<GpuJaggedImmaFoldDJob> d_imma_fold_d_jobs;
    DeviceBuf<GpuJaggedFoldW1DJob> d_fold_w_1d_jobs;
    DeviceBuf<GpuJaggedFoldEqTask> d_fold_eq_tasks;
    DeviceBuf<ExtField> d_r_eq_eff;
    DeviceBuf<uint32_t> d_imma_eq_packed;
    DeviceBuf<GpuJaggedSeg> d_res_segs;
    DeviceBuf<uint32_t> d_res_seg_terms;
    DeviceBuf<GpuJaggedActiveTerm> d_res_terms;
    DeviceBuf<GpuJaggedPairRange> d_res_ranges;
    std::vector<uint64_t> term_r_eq_off;
    std::vector<uint64_t> term_r_eq_blk_off;
    bool has_r_eq_eff = false;
    bool has_r_eq_packed = false;

    std::vector<ExtField> h_cur_d;
    std::vector<ExtField> h_cur_w;
    std::vector<ExtField> h_nxt_d;
    std::vector<ExtField> h_nxt_w;

    DeviceBuf<ExtField> d_eq_slab;
    DeviceBuf<Fp> d_dense_fp;
    DeviceBuf<Fp> d_chunk_d[2];

    // Folded ExtField buffers (either sliced from persistent IopGpuContext::d_arena or owned DeviceBufs).
    bool borrowed_folded_arena = false;
    DeviceBuf<uint8_t> owned_folded_arena;
    DeviceBuf<ExtField> d_cur_d;
    DeviceBuf<ExtField> d_cur_w;
    DeviceBuf<ExtField> d_nxt_d;
    DeviceBuf<ExtField> d_nxt_w;
    ExtField* cur_d_ptr = nullptr;
    ExtField* cur_w_ptr = nullptr;
    ExtField* nxt_d_ptr = nullptr;
    ExtField* nxt_w_ptr = nullptr;
    size_t cur_cap = 0ULL;
    size_t nxt_cap = 0ULL;

    ~Impl() {
        if (iop_profile_enabled() && ell >= 20U &&
            (prof_eval_stream_ms > 0.0 || prof_fold_stream_ms > 0.0 || prof_res_ms > 0.0)) {
            std::fprintf(stderr,
                         "[ARCHZKP_PROFILE] jagged ell=%u n_pack=%zu rs=%u chunk=%zu slots=%u "
                         "init_ms=%.2f eval_stream_ms=%.2f fold_stream_ms=%.2f res_ms=%.2f total_ms=%.2f\n",
                         ell, n_pack, stream_rounds, chunk_elems, compact_stage_slots,
                         prof_init_ms, prof_eval_stream_ms, prof_fold_stream_ms, prof_res_ms,
                         prof_init_ms + prof_eval_stream_ms + prof_fold_stream_ms + prof_res_ms);
        }
        auto& ctx = iop_ctx();
        if (compact_source != nullptr || borrowed_folded_arena) {
            ctx.sync_streams_noexcept();
        }
        cur_d_ptr = nullptr;
        cur_w_ptr = nullptr;
        nxt_d_ptr = nullptr;
        nxt_w_ptr = nullptr;
        cur_cap = 0ULL;
        nxt_cap = 0ULL;
        if (borrowed_folded_arena) {
            ctx.release_arena(true);
            borrowed_folded_arena = false;
        }
    }

    static std::array<size_t, 2> staging_elems(size_t n, size_t chunk, size_t resident) noexcept {
        const size_t first = std::min(n - resident, chunk);
        const size_t second = std::min(n - resident - first, chunk);
        return ((resident / chunk) & 1U) == 0U ? std::array{first, second} : std::array{second, first};
    }

    static ExecPlan select_plan_for_vram(size_t n, uint32_t ell, uint64_t metadata_bytes, uint64_t free_vram,
                                         bool cached_fp, bool cached_compact, uint32_t forced_rounds,
                                         bool force_stream, const CompactStaging* compact) noexcept {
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
                return {true, k, max_chunk, n, next, 0U};
            }

            for (size_t chunk = max_chunk;;) {
                if (compact != nullptr) {
                    if (compact->num_host_segments == 0ULL) {
                        return {true, k, chunk, n, next, 0U};
                    }
                    const size_t slot_bytes = compact->bytes_for(chunk);
                    if (n <= chunk) {
                        if (slot_bytes <= source_budget) return {true, k, chunk, n, next, 1U};
                    } else {
                        if (slot_bytes <= source_budget / 2ULL) return {true, k, chunk, n, next, 2U};
                        if (chunk <= min_chunk && slot_bytes <= source_budget) {
                            return {true, k, chunk, n, next, 1U};
                        }
                    }
                } else if (cached_compact) {
                    const size_t staged_bytes = chunk * sizeof(Fp);
                    if (staged_bytes <= source_budget) return {true, k, chunk, n, next, 0U};
                } else {
                    const auto slots = staging_elems(n, chunk, 0);
                    const uint64_t staged_bytes = (slots[0] + slots[1]) * sizeof(Fp);
                    if (staged_bytes <= source_budget) {
                        const size_t chunks = static_cast<size_t>((source_budget - staged_bytes) / (chunk * sizeof(Fp)));
                        const size_t resident = force_stream ? 0 : std::min(chunks, (n - 1) / chunk) * chunk;
                        return {true, k, chunk, resident, next, 0U};
                    }
                }
                if (chunk <= min_chunk) break;
                chunk = std::max(min_chunk, (chunk / 2) & ~(chunk_alignment - 1));
            }
        }
        return {};
    }

    static ExecPlan select_plan(size_t n, uint32_t ell, uint64_t metadata_bytes, uint64_t free_vram,
                                bool cached_fp, bool cached_compact, uint32_t forced_rounds = 0U,
                                bool force_stream = false, const CompactStaging* compact = nullptr) noexcept {
        if (n > kLargePackElems) {
            // Soft VRAM preference: scale smoothly with available HBM instead of hard-clamping to 8 GiB,
            // and fall back to full free_vram if even kMaxStreamRounds exceeds the soft cap.
            const uint64_t soft_vram =
                std::min<uint64_t>(free_vram, std::max<uint64_t>(kLargeDomainVram, free_vram / 2ULL));
            ExecPlan plan = select_plan_for_vram(n, ell, metadata_bytes, soft_vram, cached_fp, cached_compact,
                                                 forced_rounds, force_stream, compact);
            if (plan.valid || free_vram <= soft_vram) return plan;
        }
        return select_plan_for_vram(n, ell, metadata_bytes, free_vram, cached_fp, cached_compact,
                                    forced_rounds, force_stream, compact);
    }

    struct RawInterval {
        uint64_t beg = 0ULL;
        uint64_t end = 0ULL;
        uint32_t term_idx = 0U;
    };

    static SweepTable build_sweep_from_intervals(std::vector<GpuJaggedActiveTerm> terms,
                                                 const std::vector<RawInterval>& intervals) {
        SweepTable table;
        table.terms = std::move(terms);
        std::vector<uint64_t> coords;
        coords.reserve(2ULL * intervals.size());
        for (const auto& iv : intervals) {
            coords.push_back(iv.beg);
            coords.push_back(iv.end);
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

    static void trim_weight_plan(const GpuJaggedWeightPlan& plan,
                                 size_t n_pack_in,
                                 std::vector<GpuJaggedTerm1D>& out_1d,
                                 std::vector<GpuJaggedTerm2D>& out_2d) {
        out_1d.clear();
        out_2d.clear();
        out_1d.reserve(plan.terms_1d.size());
        out_2d.reserve(plan.terms_2d.size());
        const auto& slab = plan.eq_slab;
        for (const auto& t : plan.terms_1d) {
            if (t.len == 0ULL || t.start_offset >= n_pack_in) continue;
            const uint64_t eff_len = std::min<uint64_t>(t.len, static_cast<uint64_t>(n_pack_in) - t.start_offset);
            if (t.m_lo >= 63U) {
                if (t.eq_hi_off < slab.size() && !slab[t.eq_hi_off].is_zero()) {
                    GpuJaggedTerm1D nt = t;
                    nt.len = eff_len;
                    out_1d.push_back(nt);
                }
                continue;
            }
            const uint64_t L = 1ULL << t.m_lo;
            const uint64_t num_hi = (eff_len + L - 1ULL) >> t.m_lo;
            if (t.eq_hi_off + num_hi > slab.size()) {
                out_1d.push_back(t);
                continue;
            }
            // Trim leading/trailing zero eq_hi runs, and split interior zero gaps >= 8 rows (1 full IMMA M=8 tile)
            // while bounding splits per term to prevent O(M^2) sweep-table blowup on pathological inputs.
            uint64_t h_first = 0ULL;
            while (h_first < num_hi && slab[t.eq_hi_off + h_first].is_zero()) ++h_first;
            if (h_first >= num_hi) continue;
            uint64_t h_last = num_hi;
            while (h_last > h_first && slab[t.eq_hi_off + h_last - 1ULL].is_zero()) --h_last;

            uint64_t run_beg = h_first;
            uint32_t splits = 0U;
            constexpr uint64_t kMinSplitGap = 8ULL;
            constexpr uint32_t kMaxSplitsPerTerm = 16U;
            uint64_t h = h_first;
            while (h < h_last) {
                while (h < h_last && !slab[t.eq_hi_off + h].is_zero()) ++h;
                if (h >= h_last) break;
                const uint64_t z_beg = h;
                while (h < h_last && slab[t.eq_hi_off + h].is_zero()) ++h;
                const uint64_t z_end = h;
                if (z_end - z_beg >= kMinSplitGap && splits < kMaxSplitsPerTerm) {
                    const uint64_t shift_elems = run_beg << t.m_lo;
                    const uint64_t run_elems = std::min<uint64_t>(eff_len - shift_elems, (z_beg - run_beg) << t.m_lo);
                    GpuJaggedTerm1D nt = t;
                    nt.start_offset = t.start_offset + shift_elems;
                    nt.len = run_elems;
                    nt.eq_hi_off = t.eq_hi_off + run_beg;
                    out_1d.push_back(nt);
                    run_beg = z_end;
                    ++splits;
                }
            }
            {
                const uint64_t shift_elems = run_beg << t.m_lo;
                const uint64_t run_elems = std::min<uint64_t>(eff_len - shift_elems, (h_last - run_beg) << t.m_lo);
                GpuJaggedTerm1D nt = t;
                nt.start_offset = t.start_offset + shift_elems;
                nt.len = run_elems;
                nt.eq_hi_off = t.eq_hi_off + run_beg;
                out_1d.push_back(nt);
            }
        }
        for (const auto& t : plan.terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL || t.start_offset >= n_pack_in) continue;
            const uint64_t rem = static_cast<uint64_t>(n_pack_in) - t.start_offset;
            const uint64_t max_rows = std::min<uint64_t>(t.num_rows_2d, (rem + t.row_len_2d - 1ULL) / t.row_len_2d);
            if (t.eq_rows_off + max_rows > slab.size()) {
                out_2d.push_back(t);
                continue;
            }
            uint64_t r_first = 0ULL;
            while (r_first < max_rows && slab[t.eq_rows_off + r_first].is_zero()) ++r_first;
            if (r_first >= max_rows) continue;
            uint64_t r_last = max_rows;
            while (r_last > r_first && slab[t.eq_rows_off + r_last - 1ULL].is_zero()) --r_last;

            uint64_t run_beg = r_first;
            uint32_t splits = 0U;
            constexpr uint64_t kMinSplitGap2D = 8ULL;
            constexpr uint32_t kMaxSplitsPerTerm2D = 16U;
            uint64_t r = r_first;
            while (r < r_last) {
                while (r < r_last && !slab[t.eq_rows_off + r].is_zero()) ++r;
                if (r >= r_last) break;
                const uint64_t z_beg = r;
                while (r < r_last && slab[t.eq_rows_off + r].is_zero()) ++r;
                const uint64_t z_end = r;
                if (z_end - z_beg >= kMinSplitGap2D && splits < kMaxSplitsPerTerm2D) {
                    GpuJaggedTerm2D nt = t;
                    nt.start_offset = t.start_offset + run_beg * t.row_len_2d;
                    nt.num_rows_2d = z_beg - run_beg;
                    nt.eq_rows_off = t.eq_rows_off + run_beg;
                    out_2d.push_back(nt);
                    run_beg = z_end;
                    ++splits;
                }
            }
            {
                GpuJaggedTerm2D nt = t;
                nt.start_offset = t.start_offset + run_beg * t.row_len_2d;
                nt.num_rows_2d = r_last - run_beg;
                nt.eq_rows_off = t.eq_rows_off + run_beg;
                out_2d.push_back(nt);
            }
        }
    }

    SweepTable build_sweep_table() const {
        std::vector<GpuJaggedActiveTerm> h_terms;
        std::vector<RawInterval> intervals;
        const size_t approx_n = plan_terms_1d.size() + plan_terms_2d.size();
        h_terms.reserve(approx_n);
        intervals.reserve(approx_n);

        for (const auto& t : plan_terms_1d) {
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
            intervals.push_back(RawInterval{t.start_offset, end, tidx});
        }
        for (const auto& t : plan_terms_2d) {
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
            intervals.push_back(RawInterval{t.start_offset, end, tidx});
        }
        return build_sweep_from_intervals(std::move(h_terms), intervals);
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

    template <typename T>
    static void ensure_buf_synced(DeviceBuf<T>& buf, size_t need, cudaStream_t stream, const char* what) {
        if (need <= buf.capacity()) return;
        if (buf.capacity() != 0ULL) {
            check_cuda(cudaStreamSynchronize(stream), "jag_red grow scratch sync");
        }
        buf.alloc(std::max<size_t>(need, 256ULL), what);
    }

    static int codec_to_imma_tag(CompactFpRowSource::Codec codec) noexcept {
        using Codec = CompactFpRowSource::Codec;
        switch (codec) {
            case Codec::U8: return 0;
            case Codec::U16: return 1;
            case Codec::U32: return 2;
            case Codec::I32_MOD_P: return 3;
            default: return -1;
        }
    }

    template <int Tag>
    static void launch_imma_eval_codec(const GpuJaggedImmaJob* jobs_dev,
                                       uint32_t job_cnt,
                                       uint64_t tiles,
                                       uint32_t round_r,
                                       const uint32_t* eq_packed_ptr,
                                       const ExtField* eq_hi_ptr,
                                       IopGpuContext& ctx) {
        if (tiles == 0ULL) return;
        const unsigned blocks = static_cast<unsigned>(
            std::min<uint64_t>(IopGpuContext::kMaxReduceBlocks, tiles));
        jagged_imma_eval_r_kernel<Tag><<<blocks, 192, 0, ctx.stream>>>(
            jobs_dev, job_cnt, tiles, round_r, eq_packed_ptr, eq_hi_ptr, ctx.d_bout);
        jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
        check_cuda(cudaGetLastError(), "jagged_imma_eval_r_kernel");
    }

    template <int Tag>
    static void launch_imma_fold_d_codec(const GpuJaggedImmaFoldDJob* jobs_dev,
                                         uint32_t job_cnt,
                                         uint64_t tiles,
                                         uint32_t fold_bits,
                                         const ExtField* d_fold_w,
                                         ExtField* d_dst,
                                         IopGpuContext& ctx) {
        if (tiles == 0ULL) return;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(65535ULL, tiles));
        if (fold_bits <= 5U) {
            jagged_imma_fold_d_small_kernel<Tag><<<blocks, 96, 0, ctx.stream>>>(
                jobs_dev, job_cnt, tiles, fold_bits, d_fold_w, d_dst);
            check_cuda(cudaGetLastError(), "jagged_imma_fold_d_small_kernel");
        } else {
            jagged_imma_fold_d_kernel<Tag><<<blocks, 96, 0, ctx.stream>>>(
                jobs_dev, job_cnt, tiles, fold_bits, d_fold_w, d_dst);
            check_cuda(cudaGetLastError(), "jagged_imma_fold_d_kernel");
        }
    }

    template <int Tag>
    static void launch_narrow_fold_d_codec(const GpuJaggedImmaFoldDJob* jobs_dev,
                                           uint32_t job_cnt,
                                           uint64_t total_q,
                                           uint32_t fold_bits,
                                           const ExtField* d_fold_w,
                                           ExtField* d_dst,
                                           IopGpuContext& ctx) {
        if (total_q == 0ULL) return;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(65535ULL, (total_q + 255ULL) / 256ULL));
        const size_t smem = (1ULL << fold_bits) * sizeof(ExtField);
        jagged_fold_d_narrow_kernel<Tag><<<blocks, 256, smem, ctx.stream>>>(
            jobs_dev, job_cnt, total_q, fold_bits, d_fold_w, d_dst);
        check_cuda(cudaGetLastError(), "jagged_fold_d_narrow_kernel");
    }

    // Build pre-packed L2-resident IMMA byte-plane eq_lo basis for ALL streamed evaluation rounds r >= 0
    // (deduplicated by (eq_lo_off, m_lo); eliminates sB staging & fp_to_signed_bytes_iop from jagged_imma_eval_r_kernel!).
    void prepare_imma_eval_eq_for_round(uint32_t r, IopGpuContext& ctx) {
        has_r_eq_eff = false;
        has_r_eq_packed = false;
        term_r_eq_off.assign(plan_terms_1d.size(), UINT64_MAX);
        term_r_eq_blk_off.assign(plan_terms_1d.size(), UINT64_MAX);
        if (plan_terms_1d.empty() || !ctx.imma_supported || !jagged_imma_binary_ready()) {
            return;
        }
        const uint64_t pair_span = 1ULL << (r + 1U);
        const uint32_t min_mlo = std::max<uint32_t>(6U, r + 1U);
        std::vector<GpuJaggedFoldEqTask> build_tasks;
        std::vector<GpuJaggedFoldEqTask> pack_tasks;
        build_tasks.reserve(plan_terms_1d.size());
        pack_tasks.reserve(plan_terms_1d.size());
        std::map<std::pair<uint64_t, uint32_t>, std::pair<uint64_t, uint64_t>> dedup;
        uint64_t total_eq_elems = 0ULL;
        uint64_t total_items = 0ULL;
        uint64_t total_blks = 0ULL;
        for (size_t ti = 0ULL; ti < plan_terms_1d.size(); ++ti) {
            const auto& t = plan_terms_1d[ti];
            if (t.len == 0ULL || t.start_offset >= n_pack) continue;
            if (t.m_lo < min_mlo || (t.start_offset & (pair_span - 1ULL)) != 0ULL) continue;
            const uint64_t L = 1ULL << t.m_lo;
            const uint32_t num_k = static_cast<uint32_t>(L >> (r + 1U));
            const uint32_t num_blks = static_cast<uint32_t>(L >> 6U);
            if (num_k == 0U || num_blks == 0U) continue;
            auto [it, inserted] = dedup.emplace(std::make_pair(t.eq_lo_off, t.m_lo),
                                                std::make_pair(total_eq_elems, total_blks));
            term_r_eq_off[ti] = it->second.first;
            term_r_eq_blk_off[ti] = it->second.second;
            if (inserted) {
                if (r >= 1U) {
                    build_tasks.push_back(GpuJaggedFoldEqTask{t.eq_lo_off, total_eq_elems, total_items, num_k});
                    pack_tasks.push_back(GpuJaggedFoldEqTask{total_eq_elems, total_blks, total_blks, num_blks});
                    total_eq_elems += L;
                    total_items += num_k;
                } else {
                    pack_tasks.push_back(GpuJaggedFoldEqTask{t.eq_lo_off, total_blks, total_blks, num_blks});
                }
                total_blks += num_blks;
            }
        }
        if (pack_tasks.empty()) return;
        const size_t packed_u32 = static_cast<size_t>(total_blks) * 384ULL;
        size_t need_bytes = packed_u32 * sizeof(uint32_t) + pack_tasks.size() * sizeof(GpuJaggedFoldEqTask);
        if (r >= 1U) {
            need_bytes += static_cast<size_t>(total_eq_elems) * sizeof(ExtField);
        }
        const size_t needed = need_bytes + (64ULL << 20);
        const bool need_grow =
            (packed_u32 > d_imma_eq_packed.capacity()) || (r >= 1U && total_eq_elems > d_r_eq_eff.capacity());
        if (need_grow) {
            if (cuda_iop_effective_free_vram_bytes() < needed) {
                return;
            }
            if (cuda_query_free_vram_bytes() < needed) {
                ctx.release_idle_arena();
            }
            if (cuda_query_free_vram_bytes() < needed) {
                return;
            }
        }
        ensure_buf_synced(d_imma_eq_packed, packed_u32, ctx.stream, "jag_red d_imma_eq_packed");
        ensure_buf_synced(d_fold_eq_tasks, pack_tasks.size(), ctx.stream, "jag_red d_fold_eq_tasks");
        if (r >= 1U) {
            ensure_buf_synced(d_r_eq_eff, static_cast<size_t>(total_eq_elems), ctx.stream, "jag_red d_r_eq_eff");
            ctx.upload_host_to_dev(d_fold_eq_tasks.get(), build_tasks.data(),
                                   build_tasks.size() * sizeof(GpuJaggedFoldEqTask), false);
            const size_t smem = (1ULL << r) * sizeof(ExtField);
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(4096ULL, (total_items + 255ULL) / 256ULL));
            build_jagged_imma_eval_eq_kernel<<<blocks, 256, smem, ctx.stream>>>(
                d_fold_eq_tasks.get(), static_cast<uint32_t>(build_tasks.size()), total_items, r,
                ctx.d_fold_w, d_eq_slab.get(), d_r_eq_eff.get());
            check_cuda(cudaGetLastError(), "build_jagged_imma_eval_eq_kernel");
            has_r_eq_eff = true;
        }
        ctx.upload_host_to_dev(d_fold_eq_tasks.get(), pack_tasks.data(),
                               pack_tasks.size() * sizeof(GpuJaggedFoldEqTask), false);
        const uint64_t pack_work = total_blks * 48ULL;
        const unsigned pblocks = static_cast<unsigned>(std::min<uint64_t>(4096ULL, (pack_work + 255ULL) / 256ULL));
        const ExtField* eq_src = (r == 0U) ? d_eq_slab.get() : d_r_eq_eff.get();
        pack_jagged_imma_eval_eq_kernel<<<pblocks, 256, 0, ctx.stream>>>(
            d_fold_eq_tasks.get(), static_cast<uint32_t>(pack_tasks.size()), total_blks,
            eq_src, d_imma_eq_packed.get());
        check_cuda(cudaGetLastError(), "pack_jagged_imma_eval_eq_kernel");
        has_r_eq_packed = true;
    }

    // Build pre-folded eq_lo table on GPU for fast 1-mul-per-q W folding in fold_round(rs - 1) for ALL rs >= 1!
    void prepare_fold_w_eq_for_round(uint32_t rs, IopGpuContext& ctx) {
        has_r_eq_eff = false;
        term_r_eq_off.assign(plan_terms_1d.size(), UINT64_MAX);
        if (rs < 1U || plan_terms_1d.empty()) {
            return;
        }
        const uint64_t m = 1ULL << rs;
        std::vector<GpuJaggedFoldEqTask> tasks;
        tasks.reserve(plan_terms_1d.size());
        std::map<std::pair<uint64_t, uint32_t>, uint64_t> dedup;
        uint64_t total_items = 0ULL;
        for (size_t ti = 0ULL; ti < plan_terms_1d.size(); ++ti) {
            const auto& t = plan_terms_1d[ti];
            if (t.len == 0ULL || t.start_offset >= n_pack) continue;
            if (t.m_lo < rs || (t.start_offset & (m - 1ULL)) != 0ULL) continue;
            const uint32_t folded_len = static_cast<uint32_t>(1ULL << (t.m_lo - rs));
            auto [it, inserted] = dedup.emplace(std::make_pair(t.eq_lo_off, t.m_lo), total_items);
            term_r_eq_off[ti] = it->second;
            if (inserted) {
                tasks.push_back(GpuJaggedFoldEqTask{t.eq_lo_off, total_items, total_items, folded_len});
                total_items += folded_len;
            }
        }
        if (tasks.empty()) return;
        const size_t need_bytes = total_items * sizeof(ExtField) + tasks.size() * sizeof(GpuJaggedFoldEqTask);
        const size_t needed = need_bytes + (64ULL << 20);
        if (total_items > d_r_eq_eff.capacity()) {
            if (cuda_iop_effective_free_vram_bytes() < needed) {
                return;
            }
            if (cuda_query_free_vram_bytes() < needed) {
                ctx.release_idle_arena();
            }
            if (cuda_query_free_vram_bytes() < needed) {
                return;
            }
        }
        ensure_buf_synced(d_r_eq_eff, static_cast<size_t>(total_items), ctx.stream, "jag_red d_fold_w_eq");
        ensure_buf_synced(d_fold_eq_tasks, tasks.size(), ctx.stream, "jag_red d_fold_w_tasks");
        ctx.upload_host_to_dev(d_fold_eq_tasks.get(), tasks.data(), tasks.size() * sizeof(GpuJaggedFoldEqTask), false);
        const size_t smem = (1ULL << rs) * sizeof(ExtField);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(4096ULL, (total_items + 255ULL) / 256ULL));
        build_jagged_fold_w_eq_kernel<<<blocks, 256, smem, ctx.stream>>>(
            d_fold_eq_tasks.get(), static_cast<uint32_t>(tasks.size()), total_items, rs,
            ctx.d_fold_w, d_eq_slab.get(), d_r_eq_eff.get());
        check_cuda(cudaGetLastError(), "build_jagged_fold_w_eq_kernel");
        has_r_eq_eff = true;
    }

    // Evaluate chunk [off, off + take) of round r (r < stream_rounds) on compact_source using
    // Hopper sm_90a INT8 IMMA for aligned narrow (U8/U16/U32/I32_MOD_P) 1D blocks + exact scalar residual!
    void eval_compact_chunk_imma_or_scalar(uint32_t r,
                                           size_t off,
                                           size_t take,
                                           GpuJaggedCompactInput input,
                                           std::span<const GpuJaggedSourceSeg> chunk_segs,
                                           IopGpuContext& ctx) {
        const size_t pair_mask = (size_t(1) << (r + 1U)) - 1ULL;
        const size_t pairs = (take + pair_mask) >> (r + 1U);
        const bool can_imma =
            ctx.imma_supported && jagged_imma_binary_ready() && !chunk_segs.empty() &&
            !plan_terms_1d.empty() && has_r_eq_packed;

        auto run_full_scalar = [&]() {
            if (r == 0U) {
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                jagged_sc_eval_fp_inline_kernel<<<blocks, 256, 0, ctx.stream>>>(
                    input, static_cast<uint64_t>(off), take, pairs,
                    d_segs.get(), num_segs, d_seg_terms.get(), d_terms.get(),
                    d_eq_slab.get(), ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval0 inline");
            } else {
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
                const size_t smem = (1ULL << r) * sizeof(ExtField);
                jagged_sc_eval_folded_r_inline_kernel<<<blocks, 256, smem, ctx.stream>>>(
                    input, static_cast<uint64_t>(off), take, pairs, r, ctx.d_fold_w,
                    d_segs.get(), num_segs, d_seg_terms.get(), d_terms.get(),
                    d_eq_slab.get(), ctx.d_bout);
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                check_cuda(cudaGetLastError(), "jag_red stream eval_folded_r inline");
            }
        };

        if (!can_imma) {
            run_full_scalar();
            return;
        }

        const uint64_t chunk_beg = static_cast<uint64_t>(off);
        const uint64_t chunk_end = chunk_beg + static_cast<uint64_t>(take);
        const uint64_t pair_span = 1ULL << (r + 1U);
        const uint32_t min_mlo = std::max<uint32_t>(6U, r + 1U);

        std::array<std::vector<GpuJaggedImmaJob>, 4> imma_jobs;
        std::vector<GpuJaggedActiveTerm> res_terms;
        std::vector<RawInterval> res_intervals;

        for (size_t ti = 0ULL; ti < plan_terms_1d.size(); ++ti) {
            const auto& t = plan_terms_1d[ti];
            if (t.len == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t t_end = t.start_offset + std::min<uint64_t>(static_cast<uint64_t>(n_pack) - t.start_offset, t.len);
            const uint64_t tc_beg = std::max(chunk_beg, t.start_offset);
            const uint64_t tc_end = std::min(chunk_end, t_end);
            if (tc_beg >= tc_end) continue;

            uint32_t res_tidx = UINT32_MAX;
            auto push_res = [&](uint64_t a, uint64_t b) {
                if (a >= b) return;
                if (res_tidx == UINT32_MAX) {
                    res_tidx = static_cast<uint32_t>(res_terms.size());
                    GpuJaggedActiveTerm at{};
                    at.start_offset = t.start_offset;
                    at.row_len_2d = 0ULL;
                    at.lo_mask = t.lo_mask;
                    at.eq_off0 = t.eq_lo_off;
                    at.eq_off1 = t.eq_hi_off;
                    at.eq_off2 = 0ULL;
                    at.m_lo = t.m_lo;
                    at.is_2d = 0U;
                    res_terms.push_back(at);
                }
                res_intervals.push_back(RawInterval{a, b, res_tidx});
            };

            const bool term_ok = (t.m_lo >= min_mlo) && ((t.start_offset & (pair_span - 1ULL)) == 0ULL) &&
                                 (term_r_eq_blk_off[ti] != UINT64_MAX);
            if (!term_ok) {
                push_res(tc_beg, tc_end);
                continue;
            }

            const uint64_t L = 1ULL << t.m_lo;
            const uint64_t L_pairs = L >> 1U;
            const uint32_t k_tile_pairs = static_cast<uint32_t>(std::min<uint64_t>(L_pairs, kJaggedImmaMaxTilePairs));
            const uint32_t num_k_tiles = static_cast<uint32_t>(L_pairs / k_tile_pairs);
            const uint64_t eq_lo_base = term_r_eq_blk_off[ti];

            const auto seg_first = std::partition_point(chunk_segs.begin(), chunk_segs.end(), [&](const auto& s) {
                return s.end <= tc_beg;
            });
            const auto seg_last = std::partition_point(seg_first, chunk_segs.end(), [&](const auto& s) {
                return s.begin < tc_end;
            });

            uint64_t unc_pos = tc_beg;
            for (auto it = seg_first; it != seg_last; ++it) {
                const auto& seg = *it;
                const uint64_t sb = std::max(tc_beg, seg.begin);
                const uint64_t se = std::min(tc_end, seg.end);
                if (sb >= se) continue;

                if (seg.codec == CompactFpRowSource::Codec::IMPLICIT_ZERO) {
                    const uint64_t zb = (sb + pair_span - 1ULL) & ~(pair_span - 1ULL);
                    const uint64_t ze = se & ~(pair_span - 1ULL);
                    if (zb < ze) {
                        push_res(unc_pos, zb);
                        unc_pos = ze;
                    }
                    continue;
                }
                const int tag = codec_to_imma_tag(seg.codec);
                if (tag < 0 || seg.bytes == nullptr) continue;

                const uint64_t u_lo = sb - t.start_offset;
                const uint64_t u_hi = se - t.start_offset;
                const uint64_t h_beg = (u_lo + L - 1ULL) >> t.m_lo;
                const uint64_t h_end = u_hi >> t.m_lo;
                if (h_beg < h_end) {
                    const uint64_t g_beg = t.start_offset + (h_beg << t.m_lo);
                    const uint64_t g_end = t.start_offset + (h_end << t.m_lo);
                    push_res(unc_pos, g_beg);
                    const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
                    const uint32_t num_hi = static_cast<uint32_t>(h_end - h_beg);
                    const uint32_t num_m = (num_hi + 7U) >> 3U;
                    imma_jobs[static_cast<size_t>(tag)].push_back(GpuJaggedImmaJob{
                        seg.bytes + static_cast<size_t>(g_beg - seg.begin) * width,
                        L,
                        eq_lo_base,
                        t.eq_hi_off + h_beg,
                        0ULL,
                        num_hi,
                        num_m,
                        k_tile_pairs,
                        num_k_tiles});
                    unc_pos = g_end;
                }
            }
            push_res(unc_pos, tc_end);
        }

        const size_t total_imma_jobs =
            imma_jobs[0].size() + imma_jobs[1].size() + imma_jobs[2].size() + imma_jobs[3].size();
        if (total_imma_jobs == 0ULL) {
            run_full_scalar();
            return;
        }

        // Add all 2D terms overlapping [chunk_beg, chunk_end) to the residual table.
        for (const auto& t : plan_terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t rem = static_cast<uint64_t>(n_pack) - t.start_offset;
            const uint64_t total_2d =
                (t.num_rows_2d > (rem / t.row_len_2d)) ? rem : (t.num_rows_2d * t.row_len_2d);
            const uint64_t tc_beg = std::max(chunk_beg, t.start_offset);
            const uint64_t tc_end = std::min(chunk_end, t.start_offset + total_2d);
            if (tc_beg >= tc_end) continue;
            const uint32_t tidx = static_cast<uint32_t>(res_terms.size());
            GpuJaggedActiveTerm at{};
            at.start_offset = t.start_offset;
            at.row_len_2d = t.row_len_2d;
            at.lo_mask = t.clo_mask;
            at.eq_off0 = t.eq_rows_off;
            at.eq_off1 = t.eq_clo_off;
            at.eq_off2 = t.eq_chi_off;
            at.m_lo = t.m_lo;
            at.is_2d = 1U;
            res_terms.push_back(at);
            res_intervals.push_back(RawInterval{tc_beg, tc_end, tidx});
        }

        // Concatenate and upload all 4 codec IMMA job lists in 1 single H2D transfer.
        std::vector<GpuJaggedImmaJob> all_jobs;
        all_jobs.reserve(total_imma_jobs);
        std::array<size_t, 4> tag_off{};
        std::array<uint32_t, 4> tag_cnt{};
        std::array<uint64_t, 4> tag_tiles{};
        for (size_t tag = 0ULL; tag < 4ULL; ++tag) {
            tag_off[tag] = all_jobs.size();
            tag_cnt[tag] = static_cast<uint32_t>(imma_jobs[tag].size());
            uint64_t pref = 0ULL;
            for (auto& j : imma_jobs[tag]) {
                j.tile_prefix = pref;
                pref += static_cast<uint64_t>(j.num_m_tiles) * static_cast<uint64_t>(j.num_k_tiles);
                all_jobs.push_back(j);
            }
            tag_tiles[tag] = pref;
        }
        ensure_buf_synced(d_imma_jobs, all_jobs.size(), ctx.stream, "jag_red d_imma_jobs");
        ctx.upload_meta_to_dev(d_imma_jobs.get(), all_jobs.data(), all_jobs.size() * sizeof(GpuJaggedImmaJob));

        // Build & upload residual descriptor tables BEFORE launching IMMA kernels so all tiny
        // compute-stream DMA transfers complete ahead of compute without stalling copy_stream.
        SweepTable res_sweep;
        std::vector<GpuJaggedPairRange> h_ranges;
        size_t total_res_pairs = 0ULL;
        if (!res_intervals.empty()) {
            res_sweep = build_sweep_from_intervals(std::move(res_terms), res_intervals);
            if (!res_sweep.segs.empty()) {
                h_ranges.reserve(res_sweep.segs.size());
                for (const auto& seg : res_sweep.segs) {
                    const size_t pb = static_cast<size_t>((seg.start - chunk_beg) >> (r + 1U));
                    const size_t pe =
                        std::min(pairs, static_cast<size_t>(((seg.end - chunk_beg) + pair_span - 1ULL) >> (r + 1U)));
                    if (pb >= pe) continue;
                    if (!h_ranges.empty() && pb <= h_ranges.back().end) {
                        h_ranges.back().end = std::max(h_ranges.back().end, pe);
                    } else {
                        h_ranges.push_back(GpuJaggedPairRange{pb, pe, 0ULL});
                    }
                }
                for (auto& rg : h_ranges) {
                    rg.prefix = total_res_pairs;
                    total_res_pairs += (rg.end - rg.beg);
                }
                if (total_res_pairs > 0ULL) {
                    ensure_buf_synced(d_res_terms, res_sweep.terms.size(), ctx.stream, "jag_red d_res_terms");
                    ensure_buf_synced(d_res_segs, res_sweep.segs.size(), ctx.stream, "jag_red d_res_segs");
                    ensure_buf_synced(d_res_seg_terms, res_sweep.seg_terms.size(), ctx.stream, "jag_red d_res_seg_terms");
                    ensure_buf_synced(d_res_ranges, h_ranges.size(), ctx.stream, "jag_red d_res_ranges");
                    ctx.upload_meta_to_dev(d_res_terms.get(), res_sweep.terms.data(),
                                           res_sweep.terms.size() * sizeof(GpuJaggedActiveTerm));
                    ctx.upload_meta_to_dev(d_res_segs.get(), res_sweep.segs.data(),
                                           res_sweep.segs.size() * sizeof(GpuJaggedSeg));
                    ctx.upload_meta_to_dev(d_res_seg_terms.get(), res_sweep.seg_terms.data(),
                                           res_sweep.seg_terms.size() * sizeof(uint32_t));
                    ctx.upload_meta_to_dev(d_res_ranges.get(), h_ranges.data(),
                                           h_ranges.size() * sizeof(GpuJaggedPairRange));
                }
            }
        }

        const uint32_t* eq_packed_ptr = d_imma_eq_packed.get();
        launch_imma_eval_codec<0>(d_imma_jobs.get() + tag_off[0], tag_cnt[0], tag_tiles[0], r, eq_packed_ptr, d_eq_slab.get(), ctx);
        launch_imma_eval_codec<1>(d_imma_jobs.get() + tag_off[1], tag_cnt[1], tag_tiles[1], r, eq_packed_ptr, d_eq_slab.get(), ctx);
        launch_imma_eval_codec<2>(d_imma_jobs.get() + tag_off[2], tag_cnt[2], tag_tiles[2], r, eq_packed_ptr, d_eq_slab.get(), ctx);
        launch_imma_eval_codec<3>(d_imma_jobs.get() + tag_off[3], tag_cnt[3], tag_tiles[3], r, eq_packed_ptr, d_eq_slab.get(), ctx);

        if (total_res_pairs == 0ULL) return;

        const unsigned blocks = static_cast<unsigned>(
            std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (total_res_pairs + 255ULL) / 256ULL));
        if (r == 0U) {
            jagged_sc_eval_fp_inline_ranges_kernel<<<blocks, 256, 0, ctx.stream>>>(
                input, chunk_beg, take,
                d_res_ranges.get(), static_cast<uint32_t>(h_ranges.size()), total_res_pairs,
                d_res_segs.get(), static_cast<uint32_t>(res_sweep.segs.size()),
                d_res_seg_terms.get(), d_res_terms.get(), d_eq_slab.get(), ctx.d_bout);
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
            check_cuda(cudaGetLastError(), "jagged_sc_eval_fp_inline_ranges_kernel");
        } else {
            const size_t smem = (1ULL << r) * sizeof(ExtField);
            jagged_sc_eval_folded_r_inline_ranges_kernel<<<blocks, 256, smem, ctx.stream>>>(
                input, chunk_beg, take,
                d_res_ranges.get(), static_cast<uint32_t>(h_ranges.size()), total_res_pairs,
                r, ctx.d_fold_w,
                d_res_segs.get(), static_cast<uint32_t>(res_sweep.segs.size()),
                d_res_seg_terms.get(), d_res_terms.get(), d_eq_slab.get(), ctx.d_bout);
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
            check_cuda(cudaGetLastError(), "jagged_sc_eval_folded_r_inline_ranges_kernel");
        }
    }

    // Fold chunk [off, off + take) of round rs - 1 (ALL rs >= 1!) using Hopper IMMA (rs >= 5) or fast
    // coalesced narrow fold (1 <= rs <= 4) for D + disjoint-wave pre-folded 1D W + exact scalar residuals.
    bool try_fold_compact_chunk_imma(uint32_t rs,
                                     size_t off,
                                     size_t take,
                                     size_t out_off,
                                     size_t out_count,
                                     bool fuse_next_eval,
                                     GpuJaggedCompactInput input,
                                     std::span<const GpuJaggedSourceSeg> chunk_segs,
                                     IopGpuContext& ctx) {
        if (rs < 1U) return false;
        const bool use_imma_d = (rs >= 1U && ctx.imma_supported && jagged_imma_binary_ready());

        const uint64_t chunk_beg = static_cast<uint64_t>(off);
        const uint64_t chunk_end = chunk_beg + static_cast<uint64_t>(take);
        const uint64_t m = 1ULL << rs;

        // 1. Partition D output q in [0, out_count) into IMMA/narrow jobs + scalar q-ranges.
        std::array<std::vector<GpuJaggedImmaFoldDJob>, 4> d_jobs;
        std::vector<std::pair<size_t, size_t>> d_scalar_raw;
        for (const auto& seg : chunk_segs) {
            if (seg.codec == CompactFpRowSource::Codec::IMPLICIT_ZERO) continue;
            const uint64_t sb = std::max(chunk_beg, seg.begin);
            const uint64_t se = std::min(chunk_end, seg.end);
            if (sb >= se) continue;
            const size_t q_touch_beg = static_cast<size_t>((sb - chunk_beg) >> rs);
            const size_t q_touch_end =
                std::min(out_count, static_cast<size_t>(((se - chunk_beg) + m - 1ULL) >> rs));
            const size_t qb = static_cast<size_t>(((sb - chunk_beg) + m - 1ULL) >> rs);
            const size_t qe = static_cast<size_t>((se - chunk_beg) >> rs);
            const int tag = codec_to_imma_tag(seg.codec);
            if (tag >= 0 && seg.bytes != nullptr && qb < qe) {
                const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
                const uint32_t num_q = static_cast<uint32_t>(qe - qb);
                const uint32_t num_m = (num_q + 15U) >> 4U;
                d_jobs[static_cast<size_t>(tag)].push_back(GpuJaggedImmaFoldDJob{
                    seg.bytes + static_cast<size_t>((chunk_beg + (static_cast<uint64_t>(qb) << rs)) - seg.begin) * width,
                    static_cast<uint64_t>(qb),
                    0ULL,
                    num_q,
                    num_m});
                if (q_touch_beg < qb) d_scalar_raw.emplace_back(q_touch_beg, qb);
                if (qe < q_touch_end) d_scalar_raw.emplace_back(qe, q_touch_end);
            } else if (q_touch_beg < q_touch_end) {
                d_scalar_raw.emplace_back(q_touch_beg, q_touch_end);
            }
        }

        const size_t total_d_jobs = d_jobs[0].size() + d_jobs[1].size() + d_jobs[2].size() + d_jobs[3].size();
        if (total_d_jobs == 0ULL && !has_r_eq_eff) return false;

        // Zero output slices (handles all IMPLICIT_ZERO, gap rows, and skipped zero tiles automatically).
        ExtField* d_dst = cur_d_ptr + out_off;
        ExtField* w_dst = cur_w_ptr + out_off;
        check_cuda(cudaMemsetAsync(d_dst, 0, out_count * sizeof(ExtField), ctx.stream), "jag_red imma fold_d zero");
        check_cuda(cudaMemsetAsync(w_dst, 0, out_count * sizeof(ExtField), ctx.stream), "jag_red imma fold_w zero");

        // Launch IMMA (rs >= 5) or coalesced narrow (rs < 5) D-fold jobs (1 H2D + up to 4 codec launches).
        if (total_d_jobs > 0ULL) {
            std::vector<GpuJaggedImmaFoldDJob> all_d_jobs;
            all_d_jobs.reserve(total_d_jobs);
            std::array<size_t, 4> tag_off{};
            std::array<uint32_t, 4> tag_cnt{};
            std::array<uint64_t, 4> tag_work{};
            for (size_t tag = 0ULL; tag < 4ULL; ++tag) {
                tag_off[tag] = all_d_jobs.size();
                tag_cnt[tag] = static_cast<uint32_t>(d_jobs[tag].size());
                uint64_t pref = 0ULL;
                for (auto& j : d_jobs[tag]) {
                    j.tile_prefix = pref;
                    pref += use_imma_d ? static_cast<uint64_t>(j.num_m_tiles) : static_cast<uint64_t>(j.num_q);
                    all_d_jobs.push_back(j);
                }
                tag_work[tag] = pref;
            }
            ensure_buf_synced(d_imma_fold_d_jobs, all_d_jobs.size(), ctx.stream, "jag_red d_imma_fold_d_jobs");
            ctx.upload_meta_to_dev(d_imma_fold_d_jobs.get(), all_d_jobs.data(),
                                   all_d_jobs.size() * sizeof(GpuJaggedImmaFoldDJob));
            if (use_imma_d) {
                launch_imma_fold_d_codec<0>(d_imma_fold_d_jobs.get() + tag_off[0], tag_cnt[0], tag_work[0], rs, ctx.d_fold_w, d_dst, ctx);
                launch_imma_fold_d_codec<1>(d_imma_fold_d_jobs.get() + tag_off[1], tag_cnt[1], tag_work[1], rs, ctx.d_fold_w, d_dst, ctx);
                launch_imma_fold_d_codec<2>(d_imma_fold_d_jobs.get() + tag_off[2], tag_cnt[2], tag_work[2], rs, ctx.d_fold_w, d_dst, ctx);
                launch_imma_fold_d_codec<3>(d_imma_fold_d_jobs.get() + tag_off[3], tag_cnt[3], tag_work[3], rs, ctx.d_fold_w, d_dst, ctx);
            } else {
                launch_narrow_fold_d_codec<0>(d_imma_fold_d_jobs.get() + tag_off[0], tag_cnt[0], tag_work[0], rs, ctx.d_fold_w, d_dst, ctx);
                launch_narrow_fold_d_codec<1>(d_imma_fold_d_jobs.get() + tag_off[1], tag_cnt[1], tag_work[1], rs, ctx.d_fold_w, d_dst, ctx);
                launch_narrow_fold_d_codec<2>(d_imma_fold_d_jobs.get() + tag_off[2], tag_cnt[2], tag_work[2], rs, ctx.d_fold_w, d_dst, ctx);
                launch_narrow_fold_d_codec<3>(d_imma_fold_d_jobs.get() + tag_off[3], tag_cnt[3], tag_work[3], rs, ctx.d_fold_w, d_dst, ctx);
            }
        }

        // Launch scalar D-fold residual ranges (if any).
        if (!d_scalar_raw.empty()) {
            std::sort(d_scalar_raw.begin(), d_scalar_raw.end());
            std::vector<GpuJaggedPairRange> h_q_ranges;
            h_q_ranges.reserve(d_scalar_raw.size());
            for (const auto& [a, b] : d_scalar_raw) {
                if (a >= b) continue;
                if (!h_q_ranges.empty() && a <= h_q_ranges.back().end) {
                    h_q_ranges.back().end = std::max(h_q_ranges.back().end, b);
                } else {
                    h_q_ranges.push_back(GpuJaggedPairRange{a, b, 0ULL});
                }
            }
            size_t total_sq = 0ULL;
            for (auto& rg : h_q_ranges) {
                rg.prefix = total_sq;
                total_sq += (rg.end - rg.beg);
            }
            if (total_sq > 0ULL) {
                ensure_buf_synced(d_res_ranges, h_q_ranges.size(), ctx.stream, "jag_red d_fold_d_res_ranges");
                ctx.upload_meta_to_dev(d_res_ranges.get(), h_q_ranges.data(),
                                       h_q_ranges.size() * sizeof(GpuJaggedPairRange));
                const size_t smem = (1ULL << rs) * sizeof(ExtField);
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>(65535ULL, (total_sq + 255ULL) / 256ULL));
                jagged_sc_fold_d_scalar_ranges_kernel<<<blocks, 256, smem, ctx.stream>>>(
                    input, chunk_beg, take, rs, ctx.d_fold_w,
                    d_res_ranges.get(), static_cast<uint32_t>(h_q_ranges.size()), total_sq, d_dst);
                check_cuda(cudaGetLastError(), "jagged_sc_fold_d_scalar_ranges_kernel");
            }
        }

        // 2. Fold W using disjoint-wave pre-folded 1D terms + scalar residual for unaligned / 2D terms.
        std::vector<GpuJaggedFoldW1DJob> w1d_jobs;
        std::vector<GpuJaggedActiveTerm> w_res_terms;
        std::vector<RawInterval> w_res_intervals;
        for (size_t ti = 0ULL; ti < plan_terms_1d.size(); ++ti) {
            const auto& t = plan_terms_1d[ti];
            if (t.len == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t t_end =
                t.start_offset + std::min<uint64_t>(static_cast<uint64_t>(n_pack) - t.start_offset, t.len);
            const uint64_t tc_beg = std::max(chunk_beg, t.start_offset);
            const uint64_t tc_end = std::min(chunk_end, t_end);
            if (tc_beg >= tc_end) continue;

            uint32_t res_tidx = UINT32_MAX;
            auto push_w_res = [&](uint64_t a, uint64_t b) {
                if (a >= b) return;
                if (res_tidx == UINT32_MAX) {
                    res_tidx = static_cast<uint32_t>(w_res_terms.size());
                    GpuJaggedActiveTerm at{};
                    at.start_offset = t.start_offset;
                    at.row_len_2d = 0ULL;
                    at.lo_mask = t.lo_mask;
                    at.eq_off0 = t.eq_lo_off;
                    at.eq_off1 = t.eq_hi_off;
                    at.eq_off2 = 0ULL;
                    at.m_lo = t.m_lo;
                    at.is_2d = 0U;
                    w_res_terms.push_back(at);
                }
                w_res_intervals.push_back(RawInterval{a, b, res_tidx});
            };

            if (has_r_eq_eff && term_r_eq_off[ti] != UINT64_MAX &&
                t.m_lo >= rs && (t.start_offset & (m - 1ULL)) == 0ULL) {
                const uint64_t gb = (tc_beg + m - 1ULL) & ~(m - 1ULL);
                const uint64_t ge = tc_end & ~(m - 1ULL);
                if (gb < ge) {
                    push_w_res(tc_beg, gb);
                    const uint32_t m_lo_f = t.m_lo - rs;
                    w1d_jobs.push_back(GpuJaggedFoldW1DJob{
                        (gb - chunk_beg) >> rs,
                        (gb - t.start_offset) >> rs,
                        t.eq_hi_off,
                        term_r_eq_off[ti],
                        (1ULL << m_lo_f) - 1ULL,
                        0ULL,
                        static_cast<uint32_t>((ge - gb) >> rs),
                        m_lo_f});
                    push_w_res(ge, tc_end);
                    continue;
                }
            }
            push_w_res(tc_beg, tc_end);
        }
        for (const auto& t : plan_terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL || t.start_offset >= n_pack) continue;
            const uint64_t rem = static_cast<uint64_t>(n_pack) - t.start_offset;
            const uint64_t total_2d =
                (t.num_rows_2d > (rem / t.row_len_2d)) ? rem : (t.num_rows_2d * t.row_len_2d);
            const uint64_t tc_beg = std::max(chunk_beg, t.start_offset);
            const uint64_t tc_end = std::min(chunk_end, t.start_offset + total_2d);
            if (tc_beg >= tc_end) continue;
            const uint32_t tidx = static_cast<uint32_t>(w_res_terms.size());
            GpuJaggedActiveTerm at{};
            at.start_offset = t.start_offset;
            at.row_len_2d = t.row_len_2d;
            at.lo_mask = t.clo_mask;
            at.eq_off0 = t.eq_rows_off;
            at.eq_off1 = t.eq_clo_off;
            at.eq_off2 = t.eq_chi_off;
            at.m_lo = t.m_lo;
            at.is_2d = 1U;
            w_res_terms.push_back(at);
            w_res_intervals.push_back(RawInterval{tc_beg, tc_end, tidx});
        }

        if (!w1d_jobs.empty()) {
            std::sort(w1d_jobs.begin(), w1d_jobs.end(),
                      [](const auto& a, const auto& b) { return a.out_q_beg < b.out_q_beg; });
            std::vector<std::vector<GpuJaggedFoldW1DJob>> waves;
            std::vector<uint64_t> wave_ends;
            for (const auto& j : w1d_jobs) {
                size_t wi = 0ULL;
                for (; wi < waves.size(); ++wi) {
                    if (wave_ends[wi] <= j.out_q_beg) break;
                }
                if (wi == waves.size()) {
                    waves.emplace_back();
                    wave_ends.push_back(0ULL);
                }
                waves[wi].push_back(j);
                wave_ends[wi] = j.out_q_beg + j.count;
            }
            std::vector<GpuJaggedFoldW1DJob> flat_waves;
            flat_waves.reserve(w1d_jobs.size());
            std::vector<std::tuple<size_t, uint32_t, uint64_t>> wave_spans;
            wave_spans.reserve(waves.size());
            for (auto& w : waves) {
                const size_t woff = flat_waves.size();
                uint64_t pref = 0ULL;
                for (auto& j : w) {
                    j.prefix = pref;
                    pref += j.count;
                    flat_waves.push_back(j);
                }
                wave_spans.emplace_back(woff, static_cast<uint32_t>(w.size()), pref);
            }
            ensure_buf_synced(d_fold_w_1d_jobs, flat_waves.size(), ctx.stream, "jag_red d_fold_w_1d_jobs");
            ctx.upload_meta_to_dev(d_fold_w_1d_jobs.get(), flat_waves.data(),
                                   flat_waves.size() * sizeof(GpuJaggedFoldW1DJob));
            for (size_t wi = 0ULL; wi < wave_spans.size(); ++wi) {
                const auto& [woff, wcnt, total_wq] = wave_spans[wi];
                const unsigned blocks =
                    static_cast<unsigned>(std::min<uint64_t>(65535ULL, (total_wq + 255ULL) / 256ULL));
                if (wi == 0ULL) {
                    jagged_fold_w_prefolded_1d_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
                        d_fold_w_1d_jobs.get() + woff, wcnt, total_wq,
                        d_eq_slab.get(), d_r_eq_eff.get(), w_dst);
                } else {
                    jagged_fold_w_prefolded_1d_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
                        d_fold_w_1d_jobs.get() + woff, wcnt, total_wq,
                        d_eq_slab.get(), d_r_eq_eff.get(), w_dst);
                }
                check_cuda(cudaGetLastError(), "jagged_fold_w_prefolded_1d_kernel");
            }
        }

        if (!w_res_intervals.empty()) {
            const SweepTable w_res_sweep = build_sweep_from_intervals(std::move(w_res_terms), w_res_intervals);
            if (!w_res_sweep.segs.empty()) {
                std::vector<GpuJaggedPairRange> h_wq_ranges;
                h_wq_ranges.reserve(w_res_sweep.segs.size());
                for (const auto& seg : w_res_sweep.segs) {
                    const size_t qb = static_cast<size_t>((seg.start - chunk_beg) >> rs);
                    const size_t qe = std::min(out_count, static_cast<size_t>(((seg.end - chunk_beg) + m - 1ULL) >> rs));
                    if (qb >= qe) continue;
                    if (!h_wq_ranges.empty() && qb <= h_wq_ranges.back().end) {
                        h_wq_ranges.back().end = std::max(h_wq_ranges.back().end, qe);
                    } else {
                        h_wq_ranges.push_back(GpuJaggedPairRange{qb, qe, 0ULL});
                    }
                }
                size_t total_wq = 0ULL;
                for (auto& rg : h_wq_ranges) {
                    rg.prefix = total_wq;
                    total_wq += (rg.end - rg.beg);
                }
                if (total_wq > 0ULL) {
                    ensure_buf_synced(d_res_terms, w_res_sweep.terms.size(), ctx.stream, "jag_red w_res_terms");
                    ensure_buf_synced(d_res_segs, w_res_sweep.segs.size(), ctx.stream, "jag_red w_res_segs");
                    ensure_buf_synced(d_res_seg_terms, w_res_sweep.seg_terms.size(), ctx.stream, "jag_red w_res_st");
                    ensure_buf_synced(d_res_ranges, h_wq_ranges.size(), ctx.stream, "jag_red w_res_ranges");
                    ctx.upload_meta_to_dev(d_res_terms.get(), w_res_sweep.terms.data(),
                                           w_res_sweep.terms.size() * sizeof(GpuJaggedActiveTerm));
                    ctx.upload_meta_to_dev(d_res_segs.get(), w_res_sweep.segs.data(),
                                           w_res_sweep.segs.size() * sizeof(GpuJaggedSeg));
                    ctx.upload_meta_to_dev(d_res_seg_terms.get(), w_res_sweep.seg_terms.data(),
                                           w_res_sweep.seg_terms.size() * sizeof(uint32_t));
                    ctx.upload_meta_to_dev(d_res_ranges.get(), h_wq_ranges.data(),
                                           h_wq_ranges.size() * sizeof(GpuJaggedPairRange));
                    const size_t smem = (1ULL << rs) * sizeof(ExtField);
                    const unsigned blocks =
                        static_cast<unsigned>(std::min<size_t>(65535ULL, (total_wq + 255ULL) / 256ULL));
                    jagged_sc_fold_w_scalar_ranges_kernel<<<blocks, 256, smem, ctx.stream>>>(
                        chunk_beg, take, rs, ctx.d_fold_w,
                        d_res_segs.get(), static_cast<uint32_t>(w_res_sweep.segs.size()),
                        d_res_seg_terms.get(), d_res_terms.get(), d_eq_slab.get(),
                        d_res_ranges.get(), static_cast<uint32_t>(h_wq_ranges.size()), total_wq, w_dst);
                    check_cuda(cudaGetLastError(), "jagged_sc_fold_w_scalar_ranges_kernel");
                }
            }
        }

        // 3. Optional fused next-round evaluation on the materialized folded chunk!
        if (fuse_next_eval) {
            const size_t nxt_pairs = (out_count + 1ULL) >> 1;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (nxt_pairs + 255ULL) / 256ULL));
            jagged_sc_eval_ext_ext_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
                d_dst, w_dst, out_count, nxt_pairs, ctx.d_bout);
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
            check_cuda(cudaGetLastError(), "jag_red imma fold fused next_eval");
        }
        return true;
    }

    GpuJaggedCompactInput stage_compact_chunk_on_stream(size_t off,
                                                        size_t take,
                                                        uint32_t slot,
                                                        cudaStream_t target_stream,
                                                        IopGpuContext& ctx) {
        const auto first = std::partition_point(compact_segments.begin(), compact_segments.end(), [&](const auto& seg) {
            return seg.offset + seg.count <= off;
        });
        const auto last = std::partition_point(first, compact_segments.end(), [&](const auto& seg) {
            return seg.offset < off + take;
        });
        if (first == last) {
            h_source_segs[slot].clear();
            return {nullptr, 0U};
        }
        if (compact_stage_slots == 0U) {
            return {d_source_segs[0].get() + (first - compact_segments.begin()), static_cast<uint32_t>(last - first)};
        }

        auto& h_segs = h_source_segs[slot];
        h_segs.clear();
        size_t stage_off = 0ULL;
        for (const auto& seg : std::span(first, last)) {
            const size_t begin = std::max(off, seg.offset);
            const size_t end = std::min(off + take, seg.offset + seg.count);
            const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
            const size_t byte_off = (begin - seg.offset) * width;
            const uint8_t* bytes = nullptr;
            if (seg.device_bytes != nullptr) {
                bytes = static_cast<const uint8_t*>(seg.device_bytes) + byte_off;
            } else if (width != 0ULL) {
                stage_off = (stage_off + 15ULL) & ~size_t(15ULL);
                const size_t byte_count = (end - begin) * width;
                ARCHZKP_CHECK(stage_off + byte_count <= d_compact_stage[slot].capacity());
                bytes = d_compact_stage[slot].get() + stage_off;
                ctx.upload_host_to_dev_on_stream(d_compact_stage[slot].get() + stage_off,
                                                 seg.bytes.data() + byte_off,
                                                 byte_count, target_stream, false);
                stage_off += byte_count;
            }
            h_segs.push_back({begin, end, bytes, seg.codec});
        }
        ctx.upload_host_to_dev_on_stream(d_source_segs[slot].get(), h_segs.data(),
                                         h_segs.size() * sizeof(GpuJaggedSourceSeg), target_stream, false);
        return {d_source_segs[slot].get(), static_cast<uint32_t>(h_segs.size())};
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
            const size_t num_chunks = (n_pack - 1ULL) / chunk_elems + 1ULL;
            if (compact_stage_slots == 0U) {
                // All compact segments are already GPU-resident: coalesce into 1 GiB-elem (2^30) chunks
                // (31x fewer launches, CPU sweeps, meta uploads, and zero artificial 33.5M boundary splits!).
                const size_t res_step = std::max(chunk_elems, size_t(1) << 30);
                for (size_t off = 0ULL; off < n_pack; off += res_step) {
                    const size_t take = std::min(res_step, n_pack - off);
                    const auto first = std::partition_point(compact_segments.begin(), compact_segments.end(),
                                                            [&](const auto& seg) { return seg.offset + seg.count <= off; });
                    const auto last = std::partition_point(first, compact_segments.end(),
                                                           [&](const auto& seg) { return seg.offset < off + take; });
                    const size_t idx0 = static_cast<size_t>(first - compact_segments.begin());
                    const size_t cnt = static_cast<size_t>(last - first);
                    const GpuJaggedCompactInput inp =
                        cnt == 0ULL ? GpuJaggedCompactInput{nullptr, 0U}
                                    : GpuJaggedCompactInput{d_source_segs[0].get() + idx0, static_cast<uint32_t>(cnt)};
                    const std::span<const GpuJaggedSourceSeg> seg_sp =
                        cnt == 0ULL ? std::span<const GpuJaggedSourceSeg>{}
                                    : std::span<const GpuJaggedSourceSeg>(h_source_segs[0]).subspan(idx0, cnt);
                    launch_fn(off, take, inp, seg_sp);
                }
                ds_guard.active = false;
                return;
            }
            if (compact_stage_slots == 1U || num_chunks <= 1ULL) {
                for (size_t off = 0ULL; off < n_pack; off += chunk_elems) {
                    const size_t take = std::min(chunk_elems, n_pack - off);
                    const auto inp = stage_compact_chunk_on_stream(off, take, 0U, ctx.stream, ctx);
                    launch_fn(off, take, inp, std::span<const GpuJaggedSourceSeg>(h_source_segs[0]));
                }
                ds_guard.active = false;
                return;
            }

            // Double-buffered async host->device streaming overlapped on copy_stream vs stream!
            check_cuda(cudaEventRecord(ctx.ev_comp_done[0], ctx.stream), "jag compact init comp0");
            check_cuda(cudaEventRecord(ctx.ev_comp_done[1], ctx.stream), "jag compact init comp1");
            GpuJaggedCompactInput slot_inp[2] = {};
            auto prefetch_compact = [&](size_t c) {
                const uint32_t slot = static_cast<uint32_t>(c & 1ULL);
                const size_t off = c * chunk_elems;
                const size_t take = std::min(chunk_elems, n_pack - off);
                check_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_comp_done[slot], 0U), "jag compact wait comp");
                slot_inp[slot] = stage_compact_chunk_on_stream(off, take, slot, ctx.copy_stream, ctx);
                check_cuda(cudaEventRecord(ctx.ev_h2d_done[slot], ctx.copy_stream), "jag compact rec h2d");
            };
            prefetch_compact(0ULL);
            for (size_t c = 0ULL; c < num_chunks; ++c) {
                const uint32_t cur = static_cast<uint32_t>(c & 1ULL);
                const size_t off = c * chunk_elems;
                const size_t take = std::min(chunk_elems, n_pack - off);
                check_cuda(cudaStreamWaitEvent(ctx.stream, ctx.ev_h2d_done[cur], 0U), "jag compact wait h2d");
                launch_fn(off, take, slot_inp[cur], std::span<const GpuJaggedSourceSeg>(h_source_segs[cur]));
                check_cuda(cudaEventRecord(ctx.ev_comp_done[cur], ctx.stream), "jag compact rec comp");
                if (c + 1ULL < num_chunks) prefetch_compact(c + 1ULL);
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
                launch_fn(off, take, static_cast<const Fp*>(d_chunk_d[0].get()),
                          std::span<const GpuJaggedSourceSeg>{});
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
                launch_fn(off, std::min(chunk_elems, n_pack - off), static_cast<const Fp*>(d_chunk_d[c & 1U].get()),
                          std::span<const GpuJaggedSourceSeg>{});
            }
        }

        const size_t direct_end = is_first_pass && !dense_fp_cached ? 0 : std::min(end, resident_chunks);
        auto launch_direct = [&] {
            for (size_t c = 0; c < direct_end; ++c) {
                const size_t off = c * chunk_elems;
                launch_fn(off, std::min(chunk_elems, n_pack - off), dense_fp_ptr + off,
                          std::span<const GpuJaggedSourceSeg>{});
            }
        };
        if (end - direct_end <= 1) {
            launch_direct();
            if (direct_end < end) {
                const size_t off = direct_end * chunk_elems;
                const size_t take = std::min(chunk_elems, n_pack - off);
                const auto* p = prefetch_chunk_d_fp(off, take, is_first_pass, direct_end & 1U, ctx.stream, ctx);
                launch_fn(off, take, p, std::span<const GpuJaggedSourceSeg>{});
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
            launch_fn(off, std::min(chunk_elems, n_pack - off), slot_ptr[cur],
                      std::span<const GpuJaggedSourceSeg>{});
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
        check_cuda(cudaMemcpyAsync(h_cur_d.data(), cur_d_ptr, cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail d");
        check_cuda(cudaMemcpyAsync(h_cur_w.data(), cur_w_ptr, cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, ctx.stream),
                   "d2h jag cpu_tail w");
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag cpu_tail");
        cur_d_ptr = nullptr;
        cur_w_ptr = nullptr;
        nxt_d_ptr = nullptr;
        nxt_w_ptr = nullptr;
        cur_cap = 0ULL;
        nxt_cap = 0ULL;
        d_cur_d.reset();
        d_cur_w.reset();
        d_nxt_d.reset();
        d_nxt_w.reset();
        owned_folded_arena.reset();
        if (borrowed_folded_arena) {
            ctx.release_arena(true);
            borrowed_folded_arena = false;
        }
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
        check_cuda(cudaStreamSynchronize(ctx.copy_stream), "sync jag copy acc3");
        ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag acc3");
        ctx.clear_stage_pending_for_stream(ctx.stream);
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
    const double t0_init = iop_profile_enabled() ? iop_now_ms() : 0.0;
    auto impl = std::make_unique<Impl>();
    impl->n_pack = n_pack;
    impl->ell = ell;
    Impl::trim_weight_plan(plan, n_pack, impl->plan_terms_1d, impl->plan_terms_2d);
    const auto sweep = impl->build_sweep_table();
    {
        const auto read = source.lock_device_segments_in_range(0, n_pack);
        const auto segments = read.segments();
        if (segments.size() > UINT32_MAX) return nullptr;
        impl->compact_segments.assign(segments.begin(), segments.end());
    }
    const auto& segments = impl->compact_segments;
    const uint64_t metadata_bytes = sweep.size_bytes() + plan.eq_slab.size() * sizeof(ExtField) +
        2ULL * segments.size() * sizeof(GpuJaggedSourceSeg);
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
    ctx.ensure_init();
    const size_t cur_free = cuda_query_free_vram_bytes();
    const size_t idle_reclaim = ctx.idle_device_scratch_bytes();
    Impl::ExecPlan exec = Impl::select_plan(n_pack, ell, metadata_bytes, cur_free,
                                            false, false, forced_stream_rounds, false, &staging);
    if (idle_reclaim != 0ULL) {
        const Impl::ExecPlan exec_reclaimed = Impl::select_plan(
            n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes_with_reclaim(idle_reclaim),
            false, false, forced_stream_rounds, false, &staging);
        const bool need_reclaim =
            !exec.valid ||
            (!iop_arena_enabled_flag() && exec_reclaimed.valid) ||
            (exec_reclaimed.valid &&
             (exec_reclaimed.stream_rounds < exec.stream_rounds ||
              exec_reclaimed.compact_stage_slots > exec.compact_stage_slots));
        if (need_reclaim) {
            ctx.release_device_scratch();
            exec = Impl::select_plan(n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes(),
                                     false, false, forced_stream_rounds, false, &staging);
        }
    }
    if (!exec.valid) return nullptr;

    impl->compact_source = &source;
    impl->stream_rounds = exec.stream_rounds;
    impl->chunk_elems = exec.chunk_elems;
    impl->resident_elems = exec.resident_elems;
    impl->next_elems = exec.next_elems;
    impl->compact_stage_slots = exec.compact_stage_slots;
    DualStreamGuard guard{ctx};
    if (!plan.eq_slab.empty()) {
        impl->d_eq_slab.alloc(plan.eq_slab.size(), "compact Jagged weights");
        ctx.upload_host_to_dev(impl->d_eq_slab.get(), plan.eq_slab.data(),
                               plan.eq_slab.size() * sizeof(ExtField), false);
    }
    impl->upload_sweep_table(sweep, ctx);
    impl->d_source_segs[0].alloc(segments.size(), "compact Jagged segment descriptors 0");
    impl->h_source_segs[0].reserve(segments.size());
    if (exec.compact_stage_slots >= 2U) {
        impl->d_source_segs[1].alloc(segments.size(), "compact Jagged segment descriptors 1");
        impl->h_source_segs[1].reserve(segments.size());
    }
    const size_t stage_bytes = staging.bytes_for(exec.chunk_elems);
    for (uint32_t s = 0U; s < exec.compact_stage_slots; ++s) {
        impl->d_compact_stage[s].alloc(stage_bytes, "compact Jagged host staging");
    }
    if (exec.compact_stage_slots == 0U) {
        for (const auto& seg : segments) {
            impl->h_source_segs[0].push_back({seg.offset, seg.offset + seg.count,
                                              static_cast<const uint8_t*>(seg.device_bytes), seg.codec});
        }
        if (!impl->h_source_segs[0].empty()) {
            ctx.upload_host_to_dev(impl->d_source_segs[0].get(), impl->h_source_segs[0].data(),
                                   impl->h_source_segs[0].size() * sizeof(GpuJaggedSourceSeg), false);
        }
    }
    guard.active = false;
    if (iop_profile_enabled()) {
        impl->prof_init_ms = iop_now_ms() - t0_init;
    }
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
    Impl::trim_weight_plan(plan, impl_->n_pack, impl_->plan_terms_1d, impl_->plan_terms_2d);
    const auto sweep_table = impl_->build_sweep_table();
    const uint64_t metadata_bytes = sweep_table.size_bytes() + plan.eq_slab.size() * sizeof(ExtField);
    const size_t idle_reclaim = ctx.idle_device_scratch_bytes();
    Impl::ExecPlan exec = Impl::select_plan(impl_->n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes(),
                                            cached_d != nullptr, cached_compact, forced_stream_rounds, force_stream_d_fp);
    if (idle_reclaim != 0ULL) {
        const Impl::ExecPlan exec_reclaimed = Impl::select_plan(
            impl_->n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes_with_reclaim(idle_reclaim),
            cached_d != nullptr, cached_compact, forced_stream_rounds, force_stream_d_fp);
        if (!exec.valid || (!iop_arena_enabled_flag() && exec_reclaimed.valid) ||
            (exec_reclaimed.valid && exec_reclaimed.stream_rounds < exec.stream_rounds)) {
            ctx.release_device_scratch();
            exec = Impl::select_plan(impl_->n_pack, ell, metadata_bytes, cuda_query_free_vram_bytes(),
                                     cached_d != nullptr, cached_compact, forced_stream_rounds, force_stream_d_fp);
        }
    }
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
    const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
    auto record_eval = [&](const std::array<ExtField, 3>& ev) {
        impl_->last_evals = ev;
        impl_->last_eval_round = r;
        impl_->has_last_eval = true;
    };
    if (impl_->cached_eval_round == r) {
        impl_->cached_eval_round = UINT32_MAX;
        const bool is_c2 = impl_->cached_eval_is_c2;
        impl_->cached_eval_is_c2 = false;
        if (impl_->cached_eval_on_host) {
            impl_->cached_eval_on_host = false;
            evals_out = impl_->cached_eval_host;
        } else {
            impl_->fetch_acc3_from(impl_->d_cached_eval3.get(), evals_out);
        }
        if (is_c2) {
            ARCHZKP_CHECK(impl_->has_cur_claim && impl_->cur_claim_round == r);
            const ExtField f0 = evals_out[0];
            const ExtField c2 = evals_out[2];
            const ExtField f1 = impl_->cur_claim - f0;
            const ExtField f2 = (f1 + f1) - f0 + (c2 + c2);
            evals_out = {f0, f1, f2};
        }
        record_eval(evals_out);
        if (iop_profile_enabled()) {
            impl_->prof_res_ms += iop_now_ms() - t0_prof;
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
        record_eval(evals_out);
        if (iop_profile_enabled()) {
            impl_->prof_res_ms += iop_now_ms() - t0_prof;
        }
        return;
    }

    auto& ctx = iop_ctx();

    if (r < impl_->stream_rounds) {
        check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset jag_red acc3");

        if (r >= 1U) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), r));
        }
        if (impl_->compact_source != nullptr) {
            impl_->prepare_imma_eval_eq_for_round(r, ctx);
        }

        const size_t pair_mask = (size_t(1) << (r + 1U)) - 1ULL;
        impl_->for_each_chunk_pipelined(
            r == 0U, false, ctx,
            [&](size_t off, size_t take, auto input, std::span<const GpuJaggedSourceSeg> chunk_segs) {
                if constexpr (std::is_same_v<decltype(input), GpuJaggedCompactInput>) {
                    impl_->eval_compact_chunk_imma_or_scalar(r, off, take, input, chunk_segs, ctx);
                } else {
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
                }
            });
        impl_->fetch_acc3(evals_out);
        impl_->staged_tail_ready = r + 1U == impl_->stream_rounds;
        record_eval(evals_out);
        if (iop_profile_enabled()) {
            impl_->prof_eval_stream_ms += iop_now_ms() - t0_prof;
        }
        return;
    }

    // Resident HBM3 round r >= stream_rounds (fallback if not already fused into previous fold_round)
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (pairs + 255ULL) / 256ULL));
    const bool use_c2 = impl_->has_cur_claim && (impl_->cur_claim_round == r);
    if (use_c2) {
        jagged_sc_eval_ext_ext_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
            impl_->cur_d_ptr, impl_->cur_w_ptr, impl_->cur_len, pairs, ctx.d_bout);
    } else {
        jagged_sc_eval_ext_ext_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
            impl_->cur_d_ptr, impl_->cur_w_ptr, impl_->cur_len, pairs, ctx.d_bout);
    }
    reduce_block_sums_ext_k_kernel<3><<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_out4);
    check_cuda(cudaGetLastError(), "jag_red resident eval");
    check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_out4, 3ULL * sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red resident out3");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red resident eval");
    if (use_c2) {
        const ExtField f0 = ctx.h_scalar_out[0];
        const ExtField c2 = ctx.h_scalar_out[2];
        const ExtField f1 = impl_->cur_claim - f0;
        const ExtField f2 = (f1 + f1) - f0 + (c2 + c2);
        evals_out = {f0, f1, f2};
    } else {
        evals_out = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
    }
    record_eval(evals_out);
    if (iop_profile_enabled()) {
        impl_->prof_res_ms += iop_now_ms() - t0_prof;
    }
}

void CudaJaggedReductionSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    const double t0_prof = iop_profile_enabled() ? iop_now_ms() : 0.0;
    if (impl_->has_last_eval && impl_->last_eval_round == r) {
        impl_->cur_claim = eval_quad_at_gamma(impl_->last_evals, gamma_r);
        impl_->cur_claim_round = r + 1U;
        impl_->has_cur_claim = true;
    } else {
        impl_->has_cur_claim = false;
    }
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
        const size_t cur_plane_bytes = align_up_256(n_res * sizeof(ExtField));
        const size_t nxt_plane_bytes = align_up_256(impl_->next_elems * sizeof(ExtField));
        const size_t all4_bytes = 2ULL * cur_plane_bytes + 2ULL * nxt_plane_bytes;
        const size_t cur2_bytes = 2ULL * cur_plane_bytes;

        if (!ctx.arena_in_use && ctx.d_arena != nullptr && ctx.arena_cap >= all4_bytes) {
            uint8_t* base = ctx.acquire_arena(all4_bytes, impl_->owned_folded_arena, impl_->borrowed_folded_arena);
            impl_->cur_d_ptr = reinterpret_cast<ExtField*>(base);
            impl_->cur_w_ptr = reinterpret_cast<ExtField*>(base + cur_plane_bytes);
            impl_->nxt_d_ptr =
                (impl_->next_elems > 0ULL) ? reinterpret_cast<ExtField*>(base + 2ULL * cur_plane_bytes) : nullptr;
            impl_->nxt_w_ptr = (impl_->next_elems > 0ULL)
                                   ? reinterpret_cast<ExtField*>(base + 2ULL * cur_plane_bytes + nxt_plane_bytes)
                                   : nullptr;
            impl_->cur_cap = n_res;
            impl_->nxt_cap = impl_->next_elems;
        } else if (!ctx.arena_in_use && (iop_arena_enabled_flag() || ctx.arena_cap >= cur2_bytes) &&
                   (ctx.arena_cap >= cur2_bytes ||
                    cuda_query_free_vram_bytes_with_reclaim(ctx.arena_cap) >=
                        cur2_bytes + Impl::kHeadroom)) {
            uint8_t* base = ctx.acquire_arena(cur2_bytes, impl_->owned_folded_arena, impl_->borrowed_folded_arena);
            impl_->cur_d_ptr = reinterpret_cast<ExtField*>(base);
            impl_->cur_w_ptr = reinterpret_cast<ExtField*>(base + cur_plane_bytes);
            impl_->cur_cap = n_res;
        } else {
            impl_->d_cur_d.alloc(n_res, "malloc jag_red d_cur_d");
            impl_->d_cur_w.alloc(n_res, "malloc jag_red d_cur_w");
            impl_->cur_d_ptr = impl_->d_cur_d.get();
            impl_->cur_w_ptr = impl_->d_cur_w.get();
            impl_->cur_cap = n_res;
        }

        const bool fuse_next_eval = (r + 1U < impl_->ell) && (n_res > Impl::kCpuTailThresh);
        if (fuse_next_eval) {
            check_cuda(cudaMemsetAsync(ctx.d_acc3, 0, 3ULL * sizeof(ExtField), ctx.stream), "memset jag_red fold acc3");
        }

        auto launch_stream_fold_chunk =
            [&](size_t off, size_t take, auto input, std::span<const GpuJaggedSourceSeg> chunk_segs) {
                const size_t out_off = off >> rs;
                ARCHZKP_CHECK((out_off & 1ULL) == 0ULL);
                const size_t out_count = (take + rs_mask) >> rs;
                if constexpr (std::is_same_v<decltype(input), GpuJaggedCompactInput>) {
                    if (impl_->try_fold_compact_chunk_imma(rs, off, take, out_off, out_count, fuse_next_eval,
                                                           input, chunk_segs, ctx)) {
                        return;
                    }
                }
                const size_t work = (out_count + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(fuse_next_eval ? IopGpuContext::kMaxReduceBlocks : 65535ULL,
                                     (work + 255ULL) / 256ULL));

                if (rs == 1U) {
                    if (fuse_next_eval) {
                        jagged_sc_fold1_eval_inline_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
                            input, static_cast<uint64_t>(off), take, out_count, gamma_r,
                            impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                            impl_->d_eq_slab.get(), impl_->cur_d_ptr + out_off, impl_->cur_w_ptr + out_off,
                            ctx.d_bout);
                        jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                        check_cuda(cudaGetLastError(), "jag_red stream fold1_eval inline");
                    } else {
                        const unsigned fold_blocks = static_cast<unsigned>((out_count + 255ULL) / 256ULL);
                        jagged_sc_fold1_eval_inline_kernel<false><<<fold_blocks, 256, 0, ctx.stream>>>(
                            input, static_cast<uint64_t>(off), take, out_count, gamma_r,
                            impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                            impl_->d_eq_slab.get(), impl_->cur_d_ptr + out_off, impl_->cur_w_ptr + out_off,
                            nullptr);
                        check_cuda(cudaGetLastError(), "jag_red stream fold1 inline");
                    }
                } else {
                    const size_t smem = (1ULL << rs) * sizeof(ExtField);
                    if (fuse_next_eval) {
                        jagged_sc_fold_r_eval_inline_kernel<true><<<blocks, 256, smem, ctx.stream>>>(
                            input, static_cast<uint64_t>(off), take, out_count, rs, ctx.d_fold_w,
                            impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                            impl_->d_eq_slab.get(), impl_->cur_d_ptr + out_off, impl_->cur_w_ptr + out_off,
                            ctx.d_bout);
                        jagged_sc_accum_block_sums_kernel<<<1, 256, 0, ctx.stream>>>(ctx.d_bout, blocks, ctx.d_acc3);
                        check_cuda(cudaGetLastError(), "jag_red stream fold_r_eval inline");
                    } else {
                        jagged_sc_fold_r_eval_inline_kernel<false><<<blocks, 256, smem, ctx.stream>>>(
                            input, static_cast<uint64_t>(off), take, out_count, rs, ctx.d_fold_w,
                            impl_->d_segs.get(), impl_->num_segs, impl_->d_seg_terms.get(), impl_->d_terms.get(),
                            impl_->d_eq_slab.get(), impl_->cur_d_ptr + out_off, impl_->cur_w_ptr + out_off,
                            nullptr);
                        check_cuda(cudaGetLastError(), "jag_red stream fold_r inline");
                    }
                }
            };

        if (rs >= 2U || (rs >= 1U && impl_->compact_source != nullptr)) {
            ctx.upload_eq_weights_host(std::span<const ExtField>(impl_->saved_gammas.data(), rs));
            if (impl_->compact_source != nullptr) {
                impl_->prepare_fold_w_eq_for_round(rs, ctx);
            }
        }
        // Materialize both tables and evaluate round rs using the same reads.
        impl_->for_each_chunk_pipelined(false, impl_->staged_tail_ready, ctx, launch_stream_fold_chunk);

        if (fuse_next_eval) {
            check_cuda(cudaMemcpyAsync(ctx.h_scalar_out, ctx.d_acc3, 3ULL * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, ctx.stream),
                       "d2h jag_red fused fold acc3");
        }
        check_cuda(cudaStreamSynchronize(ctx.copy_stream), "sync jag_red stream fold copy");
        ctx.clear_stage_pending_for_stream(ctx.copy_stream);
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red stream fold");
        ctx.clear_stage_pending_for_stream(ctx.stream);
        if (fuse_next_eval) {
            impl_->cached_eval_host = {ctx.h_scalar_out[0], ctx.h_scalar_out[1], ctx.h_scalar_out[2]};
            impl_->cached_eval_round = r + 1U;
            impl_->cached_eval_on_host = true;
            impl_->cached_eval_is_c2 = false;
        }

        impl_->d_dense_fp.reset();
        impl_->d_chunk_d[0].reset();
        impl_->d_chunk_d[1].reset();
        impl_->d_source_segs[0].reset();
        impl_->d_source_segs[1].reset();
        impl_->d_compact_stage[0].reset();
        impl_->d_compact_stage[1].reset();
        impl_->d_imma_jobs.reset();
        impl_->d_imma_fold_d_jobs.reset();
        impl_->d_fold_w_1d_jobs.reset();
        impl_->d_fold_eq_tasks.reset();
        impl_->d_r_eq_eff.reset();
        impl_->d_imma_eq_packed.reset();
        impl_->d_res_segs.reset();
        impl_->d_res_seg_terms.reset();
        impl_->d_res_terms.reset();
        impl_->d_res_ranges.reset();
        impl_->compact_segments.clear();
        impl_->compact_source = nullptr;
        impl_->d_eq_slab.reset();
        impl_->d_segs.reset();
        impl_->d_seg_terms.reset();
        impl_->d_terms.reset();
        impl_->num_segs = 0U;
        impl_->cur_len = n_res;
        impl_->maybe_enter_cpu_tail();
        if (!impl_->cpu_tail_active && impl_->nxt_d_ptr == nullptr && impl_->next_elems > 0ULL) {
            impl_->d_nxt_d.alloc(impl_->next_elems, "malloc jag_red d_nxt_d");
            impl_->d_nxt_w.alloc(impl_->next_elems, "malloc jag_red d_nxt_w");
            impl_->nxt_d_ptr = impl_->d_nxt_d.get();
            impl_->nxt_w_ptr = impl_->d_nxt_w.get();
            impl_->nxt_cap = impl_->next_elems;
        }
        if (iop_profile_enabled()) {
            impl_->prof_fold_stream_ms += iop_now_ms() - t0_prof;
        }
        return;
    }

    // Resident HBM3 fold (fusing next-round evaluation with (f0, c2) claim recovery when staying on GPU!)
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const bool fuse_next_eval = (r + 1U < impl_->ell) && (pairs > Impl::kCpuTailThresh);
    const bool use_c2 = fuse_next_eval && impl_->has_cur_claim && (impl_->cur_claim_round == r + 1U);
    const size_t prefix = std::min(pairs, impl_->nxt_cap);
    const bool in_place = prefix < pairs;
    if (fuse_next_eval) {
        impl_->d_cached_eval3.ensure(3ULL, "malloc jag_red d_cached_eval3");
        if (in_place) {
            check_cuda(cudaMemsetAsync(impl_->d_cached_eval3.get(), 0, 3 * sizeof(ExtField), ctx.stream),
                       "memset jag_red sliced fold acc3");
        }
        impl_->cached_eval_round = r + 1U;
        impl_->cached_eval_on_host = false;
        impl_->cached_eval_is_c2 = use_c2;
    }

    auto launch_fold = [&](size_t off, size_t count, ExtField* d_out, ExtField* w_out) {
        const size_t input = 2 * off;
        const size_t len = std::min(2 * count, impl_->cur_len - input);
        const ExtField* d = impl_->cur_d_ptr + input;
        const ExtField* w = impl_->cur_w_ptr + input;
        if (fuse_next_eval) {
            const size_t nxt_pairs = (count + 1) / 2;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(IopGpuContext::kMaxReduceBlocks, (nxt_pairs + 255) / 256));
            if (use_c2) {
                jagged_sc_fold_eval_ext_ext_kernel<true><<<blocks, 256, 0, ctx.stream>>>(
                    d, w, len, count, gamma_r, d_out, w_out, ctx.d_bout);
            } else {
                jagged_sc_fold_eval_ext_ext_kernel<false><<<blocks, 256, 0, ctx.stream>>>(
                    d, w, len, count, gamma_r, d_out, w_out, ctx.d_bout);
            }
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
    launch_fold(0, prefix, impl_->nxt_d_ptr, impl_->nxt_w_ptr);
    if (in_place) {
        // Output [off, off + count) is below its input [2*off, 2*(off + count)).
        // The scratch prefix is even, so only the final slice can end on a partial evaluation pair.
        for (size_t off = prefix; off < pairs;) {
            const size_t count = std::min(off, pairs - off);
            launch_fold(off, count, impl_->cur_d_ptr + off, impl_->cur_w_ptr + off);
            off += count;
        }
        check_cuda(cudaMemcpyAsync(impl_->cur_d_ptr, impl_->nxt_d_ptr, prefix * sizeof(ExtField),
                                   cudaMemcpyDeviceToDevice, ctx.stream), "jag_red copy folded d prefix");
        check_cuda(cudaMemcpyAsync(impl_->cur_w_ptr, impl_->nxt_w_ptr, prefix * sizeof(ExtField),
                                   cudaMemcpyDeviceToDevice, ctx.stream), "jag_red copy folded w prefix");
    } else {
        std::swap(impl_->cur_d_ptr, impl_->nxt_d_ptr);
        std::swap(impl_->cur_w_ptr, impl_->nxt_w_ptr);
        std::swap(impl_->cur_cap, impl_->nxt_cap);
    }
    impl_->cur_len = pairs;
    impl_->maybe_enter_cpu_tail();
    if (iop_profile_enabled()) {
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red prof res fold");
        impl_->prof_res_ms += iop_now_ms() - t0_prof;
    }
}

std::pair<ExtField, ExtField> CudaJaggedReductionSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    if (impl_->cpu_tail_active) {
        ARCHZKP_CHECK(impl_->h_cur_d.size() == 1ULL && impl_->h_cur_w.size() == 1ULL);
        return {impl_->h_cur_d[0], impl_->h_cur_w[0]};
    }
    auto& ctx = iop_ctx();
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[0], impl_->cur_d_ptr, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red d_end");
    check_cuda(cudaMemcpyAsync(&ctx.h_scalar_out[1], impl_->cur_w_ptr, sizeof(ExtField),
                               cudaMemcpyDeviceToHost, ctx.stream),
               "d2h jag_red w_end");
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync jag_red endpoints");
    return {ctx.h_scalar_out[0], ctx.h_scalar_out[1]};
}

}  // namespace archzkp::cuda
