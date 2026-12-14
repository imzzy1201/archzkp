#include "archzkp/vm/vm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace archzkp {

namespace {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error (" << cudaGetErrorString(err) << ") at " << file << ":" << line << " in " << expr;
        throw std::runtime_error(oss.str());
    }
}

#define AZKP_CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

inline constexpr uint32_t NORM_GRP_SINK_BUCKETS = 256U;
inline constexpr uint32_t IDLE_SINK_BUCKETS = 8192U;
inline constexpr size_t   ACC_LIN_GPU_BUDGET_BYTES = 512ULL << 20;  // 512 MiB cap for resident d_Acc_lin
inline constexpr size_t   STAGE_SLOT_CAP_BYTES = 128ULL << 20;      // 128 MiB per double-buffer slot (256 MiB total)

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { free(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& other) noexcept {
        if (this != &other) {
            free();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n == 0) return;
        AZKP_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        count = n;
    }

    void ensure(size_t n) {
        if (n > count) {
            alloc(n);
        }
    }

    void upload(const std::vector<T>& host) {
        if (host.empty()) {
            free();
            return;
        }
        if (count != host.size()) {
            alloc(host.size());
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload_raw(const T* host_ptr, size_t n) {
        if (n == 0) {
            free();
            return;
        }
        if (count != n) {
            alloc(n);
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void zero() {
        if (ptr && count > 0) {
            AZKP_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }

    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { free(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void ensure(size_t n) {
        if (n <= count) return;
        free();
        if (n == 0) return;
        AZKP_CUDA_CHECK(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault));
        count = n;
    }

    void free() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

// Lightweight persistent host worker pool for overlapping parallel vector::resize()
// and parallel pinned-to-pageable memory copies with GPU execution.
class HostThreadPool {
public:
    explicit HostThreadPool(uint32_t num_threads = 0U) {
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0U) hw = 4U;
        if (num_threads == 0U) {
            num_threads = std::min<uint32_t>(hw, 16U);
        }
        if (num_threads < 1U) num_threads = 1U;
        n_threads_ = num_threads;
        if (n_threads_ > 1U) {
            workers_.reserve(n_threads_ - 1U);
            for (uint32_t t = 1U; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~HostThreadPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_start_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
        }
    }

    HostThreadPool(const HostThreadPool&) = delete;
    HostThreadPool& operator=(const HostThreadPool&) = delete;

    // Synchronous parallel_for over [0, count)
    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        if (count == 0) return;
        if (n_threads_ <= 1U || count == 1U) {
            fn(0U, count);
            return;
        }
        const uint32_t active = static_cast<uint32_t>(std::min<size_t>(n_threads_, count));
        auto task = [&](uint32_t tid) {
            if (tid >= active) return;
            const size_t begin = (count * tid) / active;
            const size_t end = (count * (tid + 1U)) / active;
            if (begin < end) fn(begin, end);
        };
        run_sync(task);
    }

    // Parallel memcpy for large buffers (>= 1 MiB)
    void parallel_memcpy(void* dst, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
        if (n_threads_ <= 1U || nbytes < (1ULL << 20)) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        const size_t chunks = std::min<size_t>(n_threads_, (nbytes + (256ULL << 10) - 1ULL) / (256ULL << 10));
        parallel_for(chunks, [=](size_t b, size_t e) {
            const size_t off0 = (nbytes * b) / chunks;
            const size_t off1 = (nbytes * e) / chunks;
            if (off1 > off0) {
                std::memcpy(d + off0, s + off0, off1 - off0);
            }
        });
    }

    // Execute a list of independent void() tasks in parallel (dynamic atomic work-stealing)
    void run_tasks(const std::vector<std::function<void()>>& tasks) {
        if (tasks.empty()) return;
        if (n_threads_ <= 1U || tasks.size() == 1U) {
            for (const auto& f : tasks) f();
            return;
        }
        std::atomic<size_t> next_idx{0};
        const size_t n = tasks.size();
        auto worker = [&](uint32_t) {
            for (;;) {
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                tasks[i]();
            }
        };
        run_sync(worker);
    }

private:
    void run_sync(const std::function<void(uint32_t)>& fn) {
        if (workers_.empty()) {
            fn(0U);
            return;
        }
        std::exception_ptr main_ex = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &fn;
            worker_ex_ = nullptr;
            remaining_ = static_cast<uint32_t>(workers_.size());
            ++gen_;
        }
        cv_start_.notify_all();
        try {
            fn(0U);
        } catch (...) {
            main_ex = std::current_exception();
        }
        std::exception_ptr w_ex = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0U; });
            cur_fn_ = nullptr;
            w_ex = worker_ex_;
        }
        if (main_ex) std::rethrow_exception(main_ex);
        if (w_ex) std::rethrow_exception(w_ex);
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(uint32_t)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                fn = cur_fn_;
            }
            std::exception_ptr ex = nullptr;
            try {
                if (fn) (*fn)(tid);
            } catch (...) {
                ex = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ex && !worker_ex_) worker_ex_ = ex;
                if (--remaining_ == 0U) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t n_threads_ = 1U;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    const std::function<void(uint32_t)>* cur_fn_ = nullptr;
    std::exception_ptr worker_ex_ = nullptr;
    uint64_t gen_ = 0;
    uint32_t remaining_ = 0;
    bool stop_ = false;
};

// Parallel THP-hinted pre-fault + resize helper for std::vector<T> arrays without changing BatchWitnessBus types.
struct ParallelVecAlloc {
    void* ptr = nullptr;
    size_t bytes = 0;
    std::function<void()> do_resize;
};

template <typename T>
inline void add_vec_alloc(std::vector<ParallelVecAlloc>& list, std::vector<T>& vec, size_t n) {
    vec.reserve(n);
    const size_t nbytes = n * sizeof(T);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2ULL << 20) && vec.data() != nullptr) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(vec.data());
        const uintptr_t p_aligned = p & ~static_cast<uintptr_t>(4095ULL);
        const size_t len_aligned = (static_cast<size_t>(p - p_aligned) + nbytes + 4095ULL) & ~4095ULL;
        (void)::madvise(reinterpret_cast<void*>(p_aligned), len_aligned, MADV_HUGEPAGE);
    }
#endif
    list.push_back(ParallelVecAlloc{
        static_cast<void*>(vec.data()),
        nbytes,
        [&vec, n]() { vec.resize(n); },
    });
}

inline void execute_parallel_vec_allocs(HostThreadPool& pool, std::vector<ParallelVecAlloc>& list) {
    if (list.empty()) return;
    // 1. Parallel page-faulting across all cores in 2 MiB chunks (eliminates serial 4KB fault bottleneck!)
    constexpr size_t kChunk = 2ULL << 20;
    struct ChunkRange {
        uint8_t* ptr;
        size_t len;
    };
    std::vector<ChunkRange> chunks;
    for (const auto& item : list) {
        if (item.ptr != nullptr && item.bytes >= (512ULL << 10)) {
            auto* base = static_cast<uint8_t*>(item.ptr);
            for (size_t off = 0; off < item.bytes; off += kChunk) {
                chunks.push_back(ChunkRange{base + off, std::min<size_t>(kChunk, item.bytes - off)});
            }
        }
    }
    if (!chunks.empty()) {
        pool.parallel_for(chunks.size(), [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                // Touch first byte of every 4 KiB page (or 2 MiB huge page) to map physical RAM in parallel
                volatile uint8_t* vp = chunks[i].ptr;
                for (size_t off = 0; off < chunks[i].len; off += 4096ULL) {
                    vp[off] = 0U;
                }
            }
        });
    }
    // 2. Run vector::resize() in parallel across warm, already-mapped huge pages (largest first!)
    std::sort(list.begin(), list.end(), [](const ParallelVecAlloc& a, const ParallelVecAlloc& b) {
        return a.bytes > b.bytes;
    });
    std::vector<std::function<void()>> rtasks;
    rtasks.reserve(list.size());
    for (auto& item : list) {
        rtasks.push_back(std::move(item.do_resize));
    }
    pool.run_tasks(rtasks);
}

// ============================================================================
// 1. Device-Side Public LUT & Vectorized Byte-Plane Unpack Helpers
// ============================================================================

__device__ __forceinline__ int32_t dev_lookup_silu(const int32_t* __restrict__ silu_lut, int32_t x) {
    if (x < -65536) return 0;
    if (x > 65535) return x;
    return silu_lut[x + 65536];
}

__device__ __forceinline__ int32_t dev_lookup_exp18(const int32_t* __restrict__ exp18_lut, int64_t u_diff) {
    const uint32_t b_big = (u_diff >= 65536LL) ? 1U : 0U;
    const uint32_t u_idx = b_big ? 0U : static_cast<uint32_t>(u_diff);
    const int32_t raw = exp18_lut[u_idx];
    return b_big ? 0 : raw;
}

// Pack 4 consecutive int32_t (int24) values loaded via uint4 into 3 byte-plane uint32_t words
__device__ __forceinline__ void pack_4i32_to_3planes(
    uint4 v,
    uint32_t& p0,
    uint32_t& p1,
    uint32_t& p2) {
    const uint32_t lo01 = __byte_perm(v.x, v.y, 0x5410U);
    const uint32_t lo23 = __byte_perm(v.z, v.w, 0x5410U);
    p0 = __byte_perm(lo01, lo23, 0x6420U);
    p1 = __byte_perm(lo01, lo23, 0x7531U);
    const uint32_t hi01 = __byte_perm(v.x, v.y, 0x0062U);
    const uint32_t hi23 = __byte_perm(v.z, v.w, 0x0062U);
    p2 = __byte_perm(hi01, hi23, 0x5410U);
}

// Unpack 4 consecutive packed 3-byte signed int24 weights from 3 aligned uint32_t words (12 bytes)
// using PTX prmt sign-extension (selector bit 3 = 0x8 replicates sign bit of byte 0..7).
__device__ __forceinline__ void unpack_4_i24_from_3u32(
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    int32_t& w0,
    int32_t& w1,
    int32_t& w2,
    int32_t& w3) {
    w0 = static_cast<int32_t>(__byte_perm(u0, 0U, 0xA210U));
    w1 = static_cast<int32_t>(__byte_perm(u0, u1, 0xD543U));
    w2 = static_cast<int32_t>(__byte_perm(u1, u2, 0xC432U));
    w3 = static_cast<int32_t>(__byte_perm(u2, 0U, 0xB321U));
}

// Branchless unpack of a single signed int24 weight at column c from an aligned uint32_t row buffer
__device__ __forceinline__ int32_t unpack_i24_from_row_u32_signed(const uint32_t* row_u32, uint32_t c) {
    const uint32_t off = c * 3U;
    const uint32_t w0 = off >> 2U;
    const uint32_t w1 = (off + 2U) >> 2U;
    const uint32_t u0 = row_u32[w0];
    const uint32_t u1 = row_u32[w1];
    const uint32_t r = c & 3U;
    uint32_t perm = 0xA210U;
    if (r == 1U) perm = 0xD543U;
    else if (r == 2U) perm = 0xC432U;
    else if (r == 3U) perm = 0xB321U;
    return static_cast<int32_t>(__byte_perm(u0, u1, perm));
}

// Extract raw 3 bytes (b0, b1, b2 in bits 0..23) of column c from aligned uint32_t row buffer
__device__ __forceinline__ uint32_t extract_raw_3b_from_row_u32(
    const uint32_t* row_u32,
    uint32_t w0,
    uint32_t w1,
    uint32_t perm) {
    return __byte_perm(row_u32[w0], row_u32[w1], perm);
}

__device__ __forceinline__ uint32_t col_extract_perm_raw(uint32_t c) {
    const uint32_t r = c & 3U;
    if (r == 0U) return 0x0210U;
    if (r == 1U) return 0x0543U;
    if (r == 2U) return 0x0432U;
    return 0x0321U;
}

// Safe coalesced uint32_t global load of 3 packed bytes at arbitrary byte offset (for unaligned N in test GEMM)
__device__ __forceinline__ uint32_t load_raw_3b_aligned_u32(
    const uint8_t* __restrict__ base,
    size_t byte_off,
    size_t total_bytes) {
    const size_t aligned_off = byte_off & ~3ULL;
    const uint32_t rem = static_cast<uint32_t>(byte_off & 3ULL);
    const uint32_t u0 = (aligned_off + 4ULL <= total_bytes)
                            ? *reinterpret_cast<const uint32_t*>(base + aligned_off)
                            : (static_cast<uint32_t>(base[aligned_off]) |
                               ((aligned_off + 1ULL < total_bytes) ? (static_cast<uint32_t>(base[aligned_off + 1ULL]) << 8U) : 0U) |
                               ((aligned_off + 2ULL < total_bytes) ? (static_cast<uint32_t>(base[aligned_off + 2ULL]) << 16U) : 0U));
    if (rem == 0U) return u0;
    if (rem == 1U) return u0 >> 8U;
    const size_t next_off = aligned_off + 4ULL;
    const uint32_t u1 = (next_off + 4ULL <= total_bytes)
                            ? *reinterpret_cast<const uint32_t*>(base + next_off)
                            : ((next_off < total_bytes ? static_cast<uint32_t>(base[next_off]) : 0U) |
                               ((next_off + 1ULL < total_bytes) ? (static_cast<uint32_t>(base[next_off + 1ULL]) << 8U) : 0U) |
                               ((next_off + 2ULL < total_bytes) ? (static_cast<uint32_t>(base[next_off + 2ULL]) << 16U) : 0U));
    return (rem == 2U) ? __byte_perm(u0, u1, 0x0432U) : __byte_perm(u0, u1, 0x0543U);
}

// ============================================================================
// 2. H100 sm_90a (and sm_80+) cp.async & 5-Diagonal 3x3 PTX IMMA Primitives
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_acc_m16n8k32_u8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_s8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 5-Diagonal int32 accumulator for exact 3x3 (u8, u8, s8) x (u8, u8, s8) IMMA.
// Safe for up to 256 consecutive k=32 tiles (K=8192) before flushing to int64_t:
//   max |s8|, |s16| <= 256 * 4,161,600 = 1,065,369,600 < INT32_MAX (2,147,483,647).
struct ImmaDiagAcc {
    int32_t s0[4], s8[4], s16[4], s24[4], s32[4];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] = 0;
            s8[i] = 0;
            s16[i] = 0;
            s24[i] = 0;
            s32[i] = 0;
        }
    }

    __device__ __forceinline__ void mma_3x3(
        uint32_t a0_0, uint32_t a0_1, uint32_t a0_2, uint32_t a0_3,
        uint32_t a1_0, uint32_t a1_1, uint32_t a1_2, uint32_t a1_3,
        uint32_t a2_0, uint32_t a2_1, uint32_t a2_2, uint32_t a2_3,
        uint32_t b0_0, uint32_t b0_1,
        uint32_t b1_0, uint32_t b1_1,
        uint32_t b2_0, uint32_t b2_1) {
        mma_acc_m16n8k32_u8_u8(s0[0],  s0[1],  s0[2],  s0[3],  a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
        mma_acc_m16n8k32_u8_u8(s8[0],  s8[1],  s8[2],  s8[3],  a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
        mma_acc_m16n8k32_u8_s8(s16[0], s16[1], s16[2], s16[3], a0_0, a0_1, a0_2, a0_3, b2_0, b2_1);

        mma_acc_m16n8k32_u8_u8(s8[0],  s8[1],  s8[2],  s8[3],  a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        mma_acc_m16n8k32_u8_u8(s16[0], s16[1], s16[2], s16[3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
        mma_acc_m16n8k32_u8_s8(s24[0], s24[1], s24[2], s24[3], a1_0, a1_1, a1_2, a1_3, b2_0, b2_1);

        mma_acc_m16n8k32_s8_u8(s16[0], s16[1], s16[2], s16[3], a2_0, a2_1, a2_2, a2_3, b0_0, b0_1);
        mma_acc_m16n8k32_s8_u8(s24[0], s24[1], s24[2], s24[3], a2_0, a2_1, a2_2, a2_3, b1_0, b1_1);
        mma_acc_m16n8k32_s8_s8(s32[0], s32[1], s32[2], s32[3], a2_0, a2_1, a2_2, a2_3, b2_0, b2_1);
    }

    __device__ __forceinline__ void flush_to(int64_t acc64[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc64[i] += static_cast<int64_t>(s0[i])
                      + (static_cast<int64_t>(s8[i])  << 8)
                      + (static_cast<int64_t>(s16[i]) << 16)
                      + (static_cast<int64_t>(s24[i]) << 24)
                      + (static_cast<int64_t>(s32[i]) << 32);
        }
        zero();
    }
};

// Bank-conflict-free swizzle index for sW[16][8] (uint32_t words covering k=0..31)
__device__ __forceinline__ uint32_t sw_swizzle(uint32_t c, uint32_t kg) {
    return kg ^ ((c & 4U) | ((c & 8U) >> 2U));
}

#endif  // __CUDA_ARCH__ >= 800

// Standalone 3x3 mixed u8/s8 PTX IMMA GEMM kernel for arbitrary (M, N, K):
// C_i64[M, N] = A_int24[M, K] * B_int20_packed3[K, N] (exact int64 accumulation).
// Fast path (aligned N % 16 == 0): 4-warp M_tile=64, N_tile=16 with cp.async double-buffered sRaw
// and 5-diagonal int32 IMMA accumulation.
__global__ void kernel_imma_gemm_3x3_aligned(
    const int32_t* __restrict__ A,         // (M, K)
    const uint8_t* __restrict__ B_packed,  // (K, N, 3), N % 16 == 0
    int64_t* __restrict__ C_out,           // (M, N)
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 16U;
    if (tile_n >= N) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t warp_id = tid >> 5U;  // 0..3
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

    const uint32_t unpack_c = tid & 15U;
    const uint32_t unpack_kg = tid >> 4U;
    const uint32_t unpack_w0 = (unpack_c * 3U) >> 2U;
    const uint32_t unpack_w1 = (unpack_c * 3U + 2U) >> 2U;
    const uint32_t unpack_perm = col_extract_perm_raw(unpack_c);
    const uint32_t unpack_swiz = sw_swizzle(unpack_c, unpack_kg);

    const uint32_t cp_kr = tid / 3U;
    const uint32_t cp_vec = tid - cp_kr * 3U;
    const size_t row_stride_b = static_cast<size_t>(N) * 3ULL;
    const uint8_t* b_col_base = B_packed + static_cast<size_t>(tile_n) * 3ULL;

    alignas(16) __shared__ uint8_t  sRaw[2][32][48];
    alignas(16) __shared__ uint32_t sW0[16][8];
    alignas(16) __shared__ uint32_t sW1[16][8];
    alignas(16) __shared__ uint32_t sW2[16][8];

    const uint32_t num_kt = (K + 31U) >> 5U;
    const bool k_aligned4 = ((K & 3U) == 0U);

    for (uint32_t tile_m = blockIdx.y * 64U; tile_m < M; tile_m += gridDim.y * 64U) {
        int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};
        ImmaDiagAcc diag[2];
        diag[0].zero();
        diag[1].zero();

        const uint32_t r0 = tile_m + warp_id * 16U + g_id;
        const uint32_t r1 = r0 + 8U;

        auto issue_b = [&](uint32_t kt, uint32_t stage) {
            const uint32_t gk = kt * 32U + cp_kr;
            if (tid < 96U) {
                if (gk < K) {
                    cp_async_cg_16(
                        &sRaw[stage][cp_kr][cp_vec * 16U],
                        b_col_base + static_cast<size_t>(gk) * row_stride_b + cp_vec * 16U);
                } else {
                    *reinterpret_cast<uint4*>(&sRaw[stage][cp_kr][cp_vec * 16U]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }
            cp_async_commit();
        };

        if (num_kt > 0U) {
            issue_b(0U, 0U);
        }

        uint32_t since_flush = 0U;
        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            const uint32_t st = kt & 1U;
            const uint32_t nst = st ^ 1U;
            const uint32_t k0 = kt * 32U;

            if (kt + 1U < num_kt) {
                issue_b(kt + 1U, nst);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            // Unpack B tile from sRaw[st] into conflict-free sW0/sW1/sW2
            {
                const uint32_t kr0 = unpack_kg * 4U;
                const uint32_t v0 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v1 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v2 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v3 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                sW0[unpack_c][unpack_swiz] = wp0;
                sW1[unpack_c][unpack_swiz] = wp1;
                sW2[unpack_c][unpack_swiz] = wp2;
            }

            // Load A directly into registers via uint4 (or bounds-checked when K tail)
            auto load_a4 = [&](uint32_t gr, uint32_t gk) -> uint4 {
                if (gr >= M || gk >= K) return make_uint4(0U, 0U, 0U, 0U);
                if (k_aligned4 && gk + 4U <= K) {
                    return *reinterpret_cast<const uint4*>(&A[static_cast<size_t>(gr) * K + gk]);
                }
                const int32_t* rowp = A + static_cast<size_t>(gr) * K + gk;
                const uint32_t rem = K - gk;
                return make_uint4(
                    static_cast<uint32_t>(rowp[0]),
                    (rem > 1U) ? static_cast<uint32_t>(rowp[1]) : 0U,
                    (rem > 2U) ? static_cast<uint32_t>(rowp[2]) : 0U,
                    (rem > 3U) ? static_cast<uint32_t>(rowp[3]) : 0U);
            };
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            pack_4i32_to_3planes(load_a4(r0, k0 + t_grp * 4U), a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(load_a4(r1, k0 + t_grp * 4U), a0_1, a1_1, a2_1);
            pack_4i32_to_3planes(load_a4(r0, k0 + 16U + t_grp * 4U), a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(load_a4(r1, k0 + 16U + t_grp * 4U), a0_3, a1_3, a2_3);

            __syncthreads();

            #pragma unroll
            for (uint32_t sl = 0U; sl < 2U; ++sl) {
                const uint32_t cb = sl * 8U + g_id;
                const uint32_t sw0 = sw_swizzle(cb, t_grp);
                const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
                diag[sl].mma_3x3(
                    a0_0, a0_1, a0_2, a0_3,
                    a1_0, a1_1, a1_2, a1_3,
                    a2_0, a2_1, a2_2, a2_3,
                    sW0[cb][sw0], sW0[cb][sw1],
                    sW1[cb][sw0], sW1[cb][sw1],
                    sW2[cb][sw0], sW2[cb][sw1]);
            }

            if (++since_flush == 256U) {
                diag[0].flush_to(acc64[0]);
                diag[1].flush_to(acc64[1]);
                since_flush = 0U;
            }
        }

        if (since_flush > 0U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
        }

        #pragma unroll
        for (uint32_t sl = 0U; sl < 2U; ++sl) {
            const uint32_t c0 = tile_n + sl * 8U + t_grp * 2U;
            if (r0 < M) {
                *reinterpret_cast<longlong2*>(&C_out[static_cast<size_t>(r0) * N + c0]) =
                    make_longlong2(acc64[sl][0], acc64[sl][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<longlong2*>(&C_out[static_cast<size_t>(r1) * N + c0]) =
                    make_longlong2(acc64[sl][2], acc64[sl][3]);
            }
        }
        __syncthreads();
    }
#else
    const uint32_t tid = threadIdx.x;
    for (uint32_t tile_m = blockIdx.y * 64U; tile_m < M; tile_m += gridDim.y * 64U) {
        for (uint32_t idx = tid; idx < 64U * 16U; idx += blockDim.x) {
            const uint32_t r = tile_m + (idx >> 4U);
            const uint32_t c = tile_n + (idx & 15U);
            if (r < M && c < N) {
                int64_t acc = 0LL;
                for (uint32_t k = 0U; k < K; ++k) {
                    acc += static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(
                               B_packed + (static_cast<size_t>(k) * N + c) * 3ULL));
                }
                C_out[static_cast<size_t>(r) * N + c] = acc;
            }
        }
    }
#endif
}

// Arbitrary (M, N, K) fallback for unaligned N (e.g. N=43) using vectorized uint32_t loads + 5-diagonal IMMA.
__global__ void kernel_imma_gemm_3x3_general(
    const int32_t* __restrict__ A,         // (M, K)
    const uint8_t* __restrict__ B_packed,  // (K, N, 3)
    int64_t* __restrict__ C_out,           // (M, N)
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 8U;
    if (tile_n >= N) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ uint32_t sB0[8][8];
    alignas(16) __shared__ uint32_t sB1[8][8];
    alignas(16) __shared__ uint32_t sB2[8][8];
    const size_t total_b_bytes = static_cast<size_t>(K) * N * 3ULL;

    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        int64_t acc64[4] = {0LL, 0LL, 0LL, 0LL};
        ImmaDiagAcc diag;
        diag.zero();
        uint32_t since_flush = 0U;

        const uint32_t r0 = tile_m + g_id;
        const uint32_t r1 = tile_m + g_id + 8U;

        for (uint32_t k0 = 0U; k0 < K; k0 += 32U) {
            // Load B (8 cols x 32 k) -> 64 (col, kg) words, 2 per lane using aligned uint32_t loads
            #pragma unroll
            for (uint32_t it = 0U; it < 2U; ++it) {
                const uint32_t idx = lane + it * 32U;  // 0..63
                const uint32_t n = idx & 7U;
                const uint32_t kg = idx >> 3U;         // 0..7
                const uint32_t gn = tile_n + n;
                uint32_t v0 = 0U, v1 = 0U, v2 = 0U, v3 = 0U;
                if (gn < N) {
                    const uint32_t gk0 = k0 + kg * 4U;
                    if (gk0 + 0U < K) v0 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 0U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 1U < K) v1 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 1U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 2U < K) v2 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 2U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 3U < K) v3 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 3U) * N + gn) * 3ULL, total_b_bytes);
                }
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                const uint32_t sw = sw_swizzle(n, kg);
                sB0[n][sw] = wp0;
                sB1[n][sw] = wp1;
                sB2[n][sw] = wp2;
            }
            __syncwarp();

            auto load_a4 = [&](uint32_t gr, uint32_t gk) -> uint4 {
                if (gr >= M || gk >= K) return make_uint4(0U, 0U, 0U, 0U);
                const int32_t* rowp = A + static_cast<size_t>(gr) * K + gk;
                const uint32_t rem = K - gk;
                return make_uint4(
                    static_cast<uint32_t>(rowp[0]),
                    (rem > 1U) ? static_cast<uint32_t>(rowp[1]) : 0U,
                    (rem > 2U) ? static_cast<uint32_t>(rowp[2]) : 0U,
                    (rem > 3U) ? static_cast<uint32_t>(rowp[3]) : 0U);
            };
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            pack_4i32_to_3planes(load_a4(r0, k0 + t_grp * 4U), a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(load_a4(r1, k0 + t_grp * 4U), a0_1, a1_1, a2_1);
            pack_4i32_to_3planes(load_a4(r0, k0 + 16U + t_grp * 4U), a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(load_a4(r1, k0 + 16U + t_grp * 4U), a0_3, a1_3, a2_3);

            const uint32_t sw0 = sw_swizzle(g_id, t_grp);
            const uint32_t sw1 = sw_swizzle(g_id, 4U + t_grp);
            diag.mma_3x3(
                a0_0, a0_1, a0_2, a0_3,
                a1_0, a1_1, a1_2, a1_3,
                a2_0, a2_1, a2_2, a2_3,
                sB0[g_id][sw0], sB0[g_id][sw1],
                sB1[g_id][sw0], sB1[g_id][sw1],
                sB2[g_id][sw0], sB2[g_id][sw1]);

            if (++since_flush == 256U) {
                diag.flush_to(acc64);
                since_flush = 0U;
            }
            __syncwarp();
        }
        if (since_flush > 0U) {
            diag.flush_to(acc64);
        }

        const uint32_t c0 = tile_n + t_grp * 2U;
        const uint32_t c1 = c0 + 1U;
        if (r0 < M && c0 < N) C_out[static_cast<size_t>(r0) * N + c0] = acc64[0];
        if (r0 < M && c1 < N) C_out[static_cast<size_t>(r0) * N + c1] = acc64[1];
        if (r1 < M && c0 < N) C_out[static_cast<size_t>(r1) * N + c0] = acc64[2];
        if (r1 < M && c1 < N) C_out[static_cast<size_t>(r1) * N + c1] = acc64[3];
    }
#else
    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        for (uint32_t idx = lane; idx < 16U * 8U; idx += 32U) {
            const uint32_t r = tile_m + (idx >> 3U);
            const uint32_t c = tile_n + (idx & 7U);
            if (r < M && c < N) {
                int64_t acc = 0LL;
                for (uint32_t k = 0U; k < K; ++k) {
                    acc += static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(
                               B_packed + (static_cast<size_t>(k) * N + c) * 3ULL));
                }
                C_out[static_cast<size_t>(r) * N + c] = acc;
            }
        }
    }
#endif
}

// ============================================================================
// 3. Wave Execution Kernels (Hopper sm_90a Optimized + Fused Acc_lin Capture)
// ============================================================================

__global__ void kernel_wave_embed(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ dst_emb,
    const uint32_t* __restrict__ emb_base,
    const uint8_t*  __restrict__ W_packed,
    const uint32_t* __restrict__ tok_ids,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    __shared__ uint32_t s_row[96];  // Max D=128 -> 384 bytes = 96 uint32_t words
    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const uint32_t tid_val = tok_ids[t];
    const uint32_t q_tok = tid_val / D;
    const uint32_t r_tok = tid_val - q_tok * D;
    const uint32_t wid_e = emb_base[u] + q_tok;
    const uint32_t n_words = (D * 3U) >> 2U;
    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(
        W_packed + (static_cast<size_t>(wid_e) * D * D + static_cast<size_t>(r_tok) * D) * 3ULL);
    if (c < n_words) {
        s_row[c] = row_ptr[c];
    }
    __syncthreads();
    X[(static_cast<size_t>(dst_emb[u]) * stride_T + t) * D + c] = unpack_i24_from_row_u32_signed(s_row, c);
}

// Coalesced Vectorized Decode GEMV Kernel (t_count == 1):
// Direct __ldg uint32 weight loads + double-buffered sX[2][D] (1 barrier per p instead of 8!)
// + 4x single-cycle __byte_perm sign-extend unpack.
// Grid: (num_slots * 16, 1) @ 128 threads for D=128 (8 cols/blk -> 128 blocks even on 8-slot waves!),
//       (num_slots * 1,  1) @  64 threads for D=16  (16 cols/blk).
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_gemv_vec(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t,
    uint32_t stride_T,
    int32_t* __restrict__ X) {
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 16U : 1U;
    constexpr uint32_t COLS_PER_BLK = D_CONST / COL_TILES;  // 8 (D=128) or 16 (D=16)

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    if (s_idx >= num_slots) return;

    const uint32_t tid = threadIdx.x;  // 0..127 (D=128) or 0..63 (D=16)
    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * COLS_PER_BLK;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];

    alignas(16) __shared__ int32_t sX[2][D_CONST];
    alignas(16) __shared__ int64_t sRed[4][COLS_PER_BLK];

    int64_t acc0 = 0LL, acc1 = 0LL, acc2 = 0LL, acc3 = 0LL;

    if (p0 < p1 && tid < D_CONST) {
        const uint32_t sx0 = lin_mm_src_x[p0];
        sX[0][tid] = __ldg(&X[(static_cast<size_t>(sx0) * stride_T + t) * D_CONST + tid]);
    }
    __syncthreads();

    if constexpr (D_CONST == 128U) {
        const uint32_t kr0 = tid >> 1U;   // 0..63 -> rows kr0 and kr0 + 64
        const uint32_t cq = tid & 1U;     // 0..1  -> cols c_base + cq*4 + {0..3}
        const uint32_t col_byte_off = (c_base + cq * 4U) * 3U;  // multiple of 12 -> 4-byte aligned

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t st = (p - p0) & 1U;
            const uint32_t nst = st ^ 1U;
            if (p + 1U < p1) {
                const uint32_t sx_next = lin_mm_src_x[p + 1U];
                sX[nst][tid] = __ldg(&X[(static_cast<size_t>(sx_next) * stride_T + t) * 128ULL + tid]);
            }

            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * 128ULL * 128ULL * 3ULL;
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr0) * 384ULL + col_byte_off);
            const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr0 + 64U) * 384ULL + col_byte_off);

            // Issue all 6 32-bit loads together for maximum HBM3 memory-level parallelism
            const uint32_t a0 = __ldg(wp0 + 0U);
            const uint32_t a1 = __ldg(wp0 + 1U);
            const uint32_t a2 = __ldg(wp0 + 2U);
            const uint32_t b0 = __ldg(wp1 + 0U);
            const uint32_t b1 = __ldg(wp1 + 1U);
            const uint32_t b2 = __ldg(wp1 + 2U);

            int32_t w0, w1, w2, w3;
            unpack_4_i24_from_3u32(a0, a1, a2, w0, w1, w2, w3);
            const int64_t xk0 = static_cast<int64_t>(sX[st][kr0]);
            acc0 += xk0 * static_cast<int64_t>(w0);
            acc1 += xk0 * static_cast<int64_t>(w1);
            acc2 += xk0 * static_cast<int64_t>(w2);
            acc3 += xk0 * static_cast<int64_t>(w3);

            unpack_4_i24_from_3u32(b0, b1, b2, w0, w1, w2, w3);
            const int64_t xk1 = static_cast<int64_t>(sX[st][kr0 + 64U]);
            acc0 += xk1 * static_cast<int64_t>(w0);
            acc1 += xk1 * static_cast<int64_t>(w1);
            acc2 += xk1 * static_cast<int64_t>(w2);
            acc3 += xk1 * static_cast<int64_t>(w3);

            __syncthreads();
        }

        // Reduce across 16 kr lanes per warp sharing the same cq (offsets 16, 8, 4, 2)
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
        }

        const uint32_t warp_id = tid >> 5U;
        const uint32_t lane = tid & 31U;
        if (lane < 2U) {
            sRed[warp_id][lane * 4U + 0U] = acc0;
            sRed[warp_id][lane * 4U + 1U] = acc1;
            sRed[warp_id][lane * 4U + 2U] = acc2;
            sRed[warp_id][lane * 4U + 3U] = acc3;
        }
        __syncthreads();

        if (tid < 8U) {
            const int64_t total_acc = sRed[0][tid] + sRed[1][tid] + sRed[2][tid] + sRed[3][tid];
            const uint32_t cc = c_base + tid;
            const int32_t q = sat_round_shift12(total_acc);
            const int32_t bv = beta[static_cast<size_t>(u) * 128ULL + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 128ULL + cc];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 128ULL + cc] = static_cast<int32_t>(clamp_int24(z));
        }
    } else {
        const uint32_t kr = tid >> 2U;  // 0..15
        const uint32_t cq = tid & 3U;   // 0..3 -> cols cq*4 + {0..3}
        const uint32_t col_byte_off = cq * 12U;

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t st = (p - p0) & 1U;
            const uint32_t nst = st ^ 1U;
            if (p + 1U < p1 && tid < 16U) {
                const uint32_t sx_next = lin_mm_src_x[p + 1U];
                sX[nst][tid] = __ldg(&X[(static_cast<size_t>(sx_next) * stride_T + t) * 16ULL + tid]);
            }

            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * 16ULL * 16ULL * 3ULL;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr) * 48ULL + col_byte_off);
            const uint32_t a0 = __ldg(wp + 0U);
            const uint32_t a1 = __ldg(wp + 1U);
            const uint32_t a2 = __ldg(wp + 2U);
            int32_t w0, w1, w2, w3;
            unpack_4_i24_from_3u32(a0, a1, a2, w0, w1, w2, w3);
            const int64_t xk = static_cast<int64_t>(sX[st][kr]);
            acc0 += xk * static_cast<int64_t>(w0);
            acc1 += xk * static_cast<int64_t>(w1);
            acc2 += xk * static_cast<int64_t>(w2);
            acc3 += xk * static_cast<int64_t>(w3);

            __syncthreads();
        }

        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
        }

        const uint32_t warp_id = tid >> 5U;
        const uint32_t lane = tid & 31U;
        if (lane < 4U) {
            sRed[warp_id][lane * 4U + 0U] = acc0;
            sRed[warp_id][lane * 4U + 1U] = acc1;
            sRed[warp_id][lane * 4U + 2U] = acc2;
            sRed[warp_id][lane * 4U + 3U] = acc3;
        }
        __syncthreads();

        if (tid < 16U) {
            const int64_t total_acc = sRed[0][tid] + sRed[1][tid];
            const int32_t q = sat_round_shift12(total_acc);
            const int32_t bv = beta[static_cast<size_t>(u) * 16ULL + tid];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 16ULL + tid];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 16ULL + tid] = static_cast<int32_t>(clamp_int24(z));
        }
    }
}

// Upgraded Wave Linear Scalar Kernel: M_tile = 32 tokens per block (4 tokens/thread -> 4x weight reuse!)
// with cp.async uint4 weight staging + __byte_perm int24 unpack + bank-conflict-free sX + fused Acc_lin capture.
// Grid: (num_slots * col_tiles, ceil(t_count / 32)), Block: 128 threads (8 r-lanes x 16 c-lanes).
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_scalar_tiled(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t M_TILE = 32U;
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 8U : 1U;
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;
    constexpr uint32_t K_SUBS = D_CONST / K_TILE;
    constexpr uint32_t N_CP_VECS = K_TILE * 3U;

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * M_TILE;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t tid = threadIdx.x;  // 128 threads: 8 r-lanes (r_loc=tid>>4) x 16 c-lanes (c_loc=tid&15)
    const uint32_t r_loc = tid >> 4U;  // 0..7 -> owns rows r_loc + {0, 8, 16, 24}
    const uint32_t c_loc = tid & 15U;  // 0..15
    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t rows_active = (t_count - t_tile < M_TILE) ? (t_count - t_tile) : M_TILE;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t total_kt = (p1 - p0) * K_SUBS;

    alignas(16) __shared__ uint8_t sRaw[2][K_TILE][48];
    alignas(16) __shared__ int32_t sX[M_TILE][K_TILE + 1U];  // +1 pad eliminates 8-way SMEM bank conflicts

    const uint32_t cp_r = tid / 3U;
    const uint32_t cp_v = tid - cp_r * 3U;

    int64_t acc0 = 0LL, acc1 = 0LL, acc2 = 0LL, acc3 = 0LL;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    auto issue_w = [&](uint32_t kt, uint32_t stage) {
        if (tid < N_CP_VECS) {
            const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
            const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            cp_async_cg_16(
                &sRaw[stage][cp_r][cp_v * 16U],
                w_tile + (static_cast<size_t>(k0 + cp_r) * D_CONST + c_base) * 3ULL + cp_v * 16U);
        }
        cp_async_commit();
    };

    if (total_kt > 0U) {
        issue_w(0U, 0U);
    }

    for (uint32_t kt = 0U; kt < total_kt; ++kt) {
        const uint32_t st = kt & 1U;
        const uint32_t nst = st ^ 1U;
        const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
        const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
        const uint32_t sx = lin_mm_src_x[p];
        const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST + k0;

        // Cooperatively load sX[32][K_TILE] across 128 threads
        #pragma unroll
        for (uint32_t m = 0U; m < 4U; ++m) {
            const uint32_t r = r_loc + m * 8U;
            const uint32_t t_glob = t_start + t_tile + r;
            if constexpr (K_TILE == 32U) {
                if (r < rows_active) {
                    const int32_t* xrow = x_sx_base + static_cast<size_t>(t_glob) * D_CONST;
                    sX[r][c_loc] = xrow[c_loc];
                    sX[r][c_loc + 16U] = xrow[c_loc + 16U];
                } else {
                    sX[r][c_loc] = 0;
                    sX[r][c_loc + 16U] = 0;
                }
            } else {
                sX[r][c_loc] = (r < rows_active)
                                   ? x_sx_base[static_cast<size_t>(t_glob) * D_CONST + c_loc]
                                   : 0;
            }
        }

        if (kt + 1U < total_kt) {
            issue_w(kt + 1U, nst);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kr = 0U; kr < K_TILE; ++kr) {
            const int64_t wv = static_cast<int64_t>(unpack_i24_from_row_u32_signed(
                reinterpret_cast<const uint32_t*>(&sRaw[st][kr][0]), c_loc));
            acc0 += static_cast<int64_t>(sX[r_loc +  0U][kr]) * wv;
            acc1 += static_cast<int64_t>(sX[r_loc +  8U][kr]) * wv;
            acc2 += static_cast<int64_t>(sX[r_loc + 16U][kr]) * wv;
            acc3 += static_cast<int64_t>(sX[r_loc + 24U][kr]) * wv;
        }
        __syncthreads();
    }
#else
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t sx = lin_mm_src_x[p];
        const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
        for (uint32_t k = 0U; k < D_CONST; ++k) {
            const int64_t wv = static_cast<int64_t>(
                unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + c_base + c_loc) * 3ULL));
            if (r_loc +  0U < rows_active) acc0 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc +  0U) * D_CONST + k]) * wv;
            if (r_loc +  8U < rows_active) acc1 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc +  8U) * D_CONST + k]) * wv;
            if (r_loc + 16U < rows_active) acc2 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc + 16U) * D_CONST + k]) * wv;
            if (r_loc + 24U < rows_active) acc3 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc + 24U) * D_CONST + k]) * wv;
        }
    }
#endif

    const uint32_t cc = c_base + c_loc;
    const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const uint32_t d_drawer = dst_lin[u];
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    auto store_row = [&](uint32_t r, int64_t acc) {
        if (r >= rows_active) return;
        const uint32_t t = t_start + t_tile + r;
        const int32_t q = sat_round_shift12(acc);
        const int32_t rv = X[(static_cast<size_t>(s_res) * stride_T + t) * D_CONST + cc];
        const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) + r_en * static_cast<int64_t>(rv);
        const int32_t out_val = static_cast<int32_t>(clamp_int24(z));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (s_idx + r) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
        } else {
            X[(static_cast<size_t>(d_drawer) * stride_T + t) * D_CONST + cc] = out_val;
            if (acc_out_opt != nullptr) {
                acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
            }
        }
    };
    store_row(r_loc +  0U, acc0);
    store_row(r_loc +  8U, acc1);
    store_row(r_loc + 16U, acc2);
    store_row(r_loc + 24U, acc3);
}

// Hopper sm_90a 3x3 PTX IMMA Kernel — Batch/Prefill Path (t_count > 16):
// Parameterized by NUM_WARPS:
//   NUM_WARPS=4 -> M_tile=64  (128 threads, 4x weight reuse, <= 128 regs -> 4 blocks/SM!)
//   NUM_WARPS=8 -> M_tile=128 (256 threads, 8x weight reuse -> 2x HBM reduction at T>=128, 2 blocks/SM!)
// Zero sX SMEM (direct uint4 register load + __byte_perm), cp.async.cg double-buffered sRaw,
// conflict-free swizzled sW0/sW1/sW2, 5-diagonal int32 IMMA accumulation, zero sRed, fused Acc_lin capture!
template <uint32_t D_CONST, uint32_t NUM_WARPS>
__launch_bounds__(NUM_WARPS * 32U, 16U / NUM_WARPS)
__global__ void kernel_wave_linear_imma_batch(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t M_TILE = NUM_WARPS * 16U;
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 8U : 1U;
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;
    constexpr uint32_t K_SUBS = D_CONST / K_TILE;  // 4 for D=128, 1 for D=16
    constexpr uint32_t N_CP_VECS = K_TILE * 3U;    // 96 for D=128, 48 for D=16

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * M_TILE;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t rows_active = (t_count - t_tile < M_TILE) ? (t_count - t_tile) : M_TILE;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..(NUM_WARPS*32 - 1)
    const uint32_t warp_id = tid >> 5U;  // 0..(NUM_WARPS - 1) -> owns 16 rows [warp_id*16 .. warp_id*16+15]
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

    alignas(16) __shared__ uint8_t  sRaw[2][K_TILE][48];
    alignas(16) __shared__ uint32_t sW0[16][8];
    alignas(16) __shared__ uint32_t sW1[16][8];
    alignas(16) __shared__ uint32_t sW2[16][8];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};
    ImmaDiagAcc diag[2];
    diag[0].zero();
    diag[1].zero();

    const uint32_t total_kt = (p1 - p0) * K_SUBS;
    const uint32_t r0 = warp_id * 16U + g_id;
    const bool r0_valid = (r0 < rows_active);
    const bool r1_valid = (r0 + 8U < rows_active);
    const uint32_t t0_glob = t_start + t_tile + r0;

    auto issue_w = [&](uint32_t kt, uint32_t stage) {
        if (tid < N_CP_VECS) {
            const uint32_t cp_kr = tid / 3U;
            const uint32_t cp_vec = tid - cp_kr * 3U;
            const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
            const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            cp_async_cg_16(
                &sRaw[stage][cp_kr][cp_vec * 16U],
                w_tile + (static_cast<size_t>(k0 + cp_kr) * D_CONST + c_base) * 3ULL + cp_vec * 16U);
        }
        cp_async_commit();
    };

    if (total_kt > 0U) {
        issue_w(0U, 0U);
    }

    uint32_t since_flush = 0U;
    for (uint32_t kt = 0U; kt < total_kt; ++kt) {
        const uint32_t st = kt & 1U;
        const uint32_t nst = st ^ 1U;
        const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
        const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
        const uint32_t sx = lin_mm_src_x[p];

        if (kt + 1U < total_kt) {
            issue_w(kt + 1U, nst);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Unpack W from sRaw[st] into conflict-free sW0/sW1/sW2 (128 threads -> 1 entry each; recomputed inline to cut register pressure!)
        if (tid < 128U) {
            const uint32_t unpack_c = tid & 15U;
            const uint32_t unpack_kg = tid >> 4U;  // 0..7
            const uint32_t unpack_w0 = (unpack_c * 3U) >> 2U;
            const uint32_t unpack_w1 = (unpack_c * 3U + 2U) >> 2U;
            const uint32_t unpack_perm = col_extract_perm_raw(unpack_c);
            const uint32_t unpack_swiz = sw_swizzle(unpack_c, unpack_kg);
            if constexpr (D_CONST == 128U) {
                const uint32_t kr0 = unpack_kg * 4U;
                const uint32_t v0 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v1 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v2 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v3 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                sW0[unpack_c][unpack_swiz] = wp0;
                sW1[unpack_c][unpack_swiz] = wp1;
                sW2[unpack_c][unpack_swiz] = wp2;
            } else {
                if (unpack_kg < 4U) {
                    const uint32_t kr0 = unpack_kg * 4U;
                    const uint32_t v0 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v1 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v2 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v3 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                    uint32_t wp0, wp1, wp2;
                    pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                    sW0[unpack_c][unpack_swiz] = wp0;
                    sW1[unpack_c][unpack_swiz] = wp1;
                    sW2[unpack_c][unpack_swiz] = wp2;
                } else {
                    sW0[unpack_c][unpack_swiz] = 0U;
                    sW1[unpack_c][unpack_swiz] = 0U;
                    sW2[unpack_c][unpack_swiz] = 0U;
                }
            }
        }

        // Load X directly into registers via 16-byte aligned uint4 loads (0 SMEM for X!)
        const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        uint32_t a1_0, a1_1, a1_2, a1_3;
        uint32_t a2_0, a2_1, a2_2, a2_3;
        const uint4 vx0 = r0_valid
                              ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + t_grp * 4U])
                              : make_uint4(0U, 0U, 0U, 0U);
        const uint4 vx1 = r1_valid
                              ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob + 8U) * D_CONST + k0 + t_grp * 4U])
                              : make_uint4(0U, 0U, 0U, 0U);
        pack_4i32_to_3planes(vx0, a0_0, a1_0, a2_0);
        pack_4i32_to_3planes(vx1, a0_1, a1_1, a2_1);
        if constexpr (D_CONST == 128U) {
            const uint4 vx2 = r0_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            const uint4 vx3 = r1_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob + 8U) * D_CONST + k0 + 16U + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            pack_4i32_to_3planes(vx2, a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(vx3, a0_3, a1_3, a2_3);
        } else {
            a0_2 = 0U; a1_2 = 0U; a2_2 = 0U;
            a0_3 = 0U; a1_3 = 0U; a2_3 = 0U;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t sl = 0U; sl < 2U; ++sl) {
            const uint32_t cb = sl * 8U + g_id;
            const uint32_t sw0 = sw_swizzle(cb, t_grp);
            const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
            diag[sl].mma_3x3(
                a0_0, a0_1, a0_2, a0_3,
                a1_0, a1_1, a1_2, a1_3,
                a2_0, a2_1, a2_2, a2_3,
                sW0[cb][sw0], sW0[cb][sw1],
                sW1[cb][sw0], sW1[cb][sw1],
                sW2[cb][sw0], sW2[cb][sw1]);
        }

        if (++since_flush == 256U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
            since_flush = 0U;
        }
    }

    if (since_flush > 0U) {
        diag[0].flush_to(acc64[0]);
        diag[1].flush_to(acc64[1]);
    }

    // Direct register epilogue (zero sRed SMEM, vectorized int2 / longlong2 stores!)
    const uint32_t d_drawer = dst_lin[u];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const int32_t* beta_u = beta + static_cast<size_t>(u) * D_CONST;
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    auto store_pair = [&](bool valid, uint32_t r_local, uint32_t t_g, uint32_t cc0, int64_t a0, int64_t a1) {
        if (!valid) return;
        const int2 bv = *reinterpret_cast<const int2*>(&beta_u[cc0]);
        const int2 rv = *reinterpret_cast<const int2*>(&X[(static_cast<size_t>(s_res) * stride_T + t_g) * D_CONST + cc0]);
        const int32_t q0 = sat_round_shift12(a0);
        const int32_t q1 = sat_round_shift12(a1);
        const int32_t o0 = static_cast<int32_t>(clamp_int24(static_cast<int64_t>(q0) + static_cast<int64_t>(bv.x) + r_en * static_cast<int64_t>(rv.x)));
        const int32_t o1 = static_cast<int32_t>(clamp_int24(static_cast<int64_t>(q1) + static_cast<int64_t>(bv.y) + r_en * static_cast<int64_t>(rv.y)));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (s_idx + r_local) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc0], static_cast<unsigned int>(o0));
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc0 + 1U], static_cast<unsigned int>(o1));
        } else {
            *reinterpret_cast<int2*>(&X[(static_cast<size_t>(d_drawer) * stride_T + t_g) * D_CONST + cc0]) = make_int2(o0, o1);
            if (acc_out_opt != nullptr) {
                *reinterpret_cast<longlong2*>(&acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t_g) * D_CONST + cc0]) =
                    make_longlong2(a0, a1);
            }
        }
    };

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t cc0 = c_base + sl * 8U + t_grp * 2U;
        store_pair(r0_valid, r0, t0_glob, cc0, acc64[sl][0], acc64[sl][1]);
        store_pair(r1_valid, r0 + 8U, t0_glob + 8U, cc0, acc64[sl][2], acc64[sl][3]);
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t = t_start + t_tile + r;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < 16U) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t sx = lin_mm_src_x[p];
                const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
                for (uint32_t k = 0U; k < D_CONST; ++k) {
                    acc += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t) * D_CONST + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + cc) * 3ULL));
                }
            }
            const int32_t q = sat_round_shift12(acc);
            const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D_CONST + cc];
            const int32_t out_val = static_cast<int32_t>(clamp_int24(
                static_cast<int64_t>(q) + static_cast<int64_t>(bv) + static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv)));
            if (idle_sink_opt != nullptr) {
                const uint32_t bucket = (s_idx + r) & (IDLE_SINK_BUCKETS - 1U);
                atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
            } else {
                X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D_CONST + cc] = out_val;
                if (acc_out_opt != nullptr) {
                    const uint32_t out_slot = acc_index_by_u ? u : s_idx;
                    acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
                }
            }
        }
    }
#endif
}

// Hopper sm_90a 3x3 PTX IMMA Kernel — Small-Batch Path (2 <= t_count <= 16):
// M_tile = 16, N_tile = 16, Split-K across 4 warps (k0 = warp_id * 32), cp.async double-buffered sRaw,
// direct uint4 X register load (0 sX SMEM), 5-diagonal int32 IMMA accumulation, fused Acc_lin capture!
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_imma_m16(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 8U : 1U;
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * 16U;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t rows_active = (t_count - t_tile < 16U) ? (t_count - t_tile) : 16U;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t warp_id = tid >> 5U;  // 0..3 -> owns k0 = warp_id * 32
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3
    const uint32_t k0 = warp_id * 32U;

    alignas(16) __shared__ uint8_t  sRaw[2][4][K_TILE][48];
    alignas(16) __shared__ uint32_t sW0[4][16][8];
    alignas(16) __shared__ uint32_t sW1[4][16][8];
    alignas(16) __shared__ uint32_t sW2[4][16][8];
    alignas(16) __shared__ int64_t  sRed[4][16][16];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};

    if (k0 < D_CONST) {
        ImmaDiagAcc diag[2];
        diag[0].zero();
        diag[1].zero();

        const bool r0_valid = (g_id < rows_active);
        const bool r1_valid = ((g_id + 8U) < rows_active);
        const uint32_t t0_glob = t_start + t_tile + g_id;
        const uint32_t t1_glob = t_start + t_tile + g_id + 8U;
        const uint32_t n_p = p1 - p0;

        auto issue_w_warp = [&](uint32_t p, uint32_t stage) {
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            constexpr uint32_t N_VECS = K_TILE * 3U;
            #pragma unroll
            for (uint32_t vi = lane; vi < N_VECS; vi += 32U) {
                const uint32_t kr = vi / 3U;
                const uint32_t vc = vi - kr * 3U;
                cp_async_cg_16(
                    &sRaw[stage][warp_id][kr][vc * 16U],
                    w_tile + (static_cast<size_t>(k0 + kr) * D_CONST + c_base) * 3ULL + vc * 16U);
            }
            cp_async_commit();
        };

        if (n_p > 0U) {
            issue_w_warp(p0, 0U);
        }

        uint32_t since_flush = 0U;
        for (uint32_t pi = 0U; pi < n_p; ++pi) {
            const uint32_t p = p0 + pi;
            const uint32_t st = pi & 1U;
            const uint32_t nst = st ^ 1U;
            const uint32_t sx = lin_mm_src_x[p];

            if (pi + 1U < n_p) {
                issue_w_warp(p + 1U, nst);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();

            // Unpack 128 (c, kg) entries across 32 lanes (4 iters/lane)
            #pragma unroll
            for (uint32_t it = 0U; it < 4U; ++it) {
                const uint32_t idx = lane + it * 32U;
                const uint32_t c = idx & 15U;
                const uint32_t kg = idx >> 4U;
                const uint32_t sw = sw_swizzle(c, kg);
                if constexpr (D_CONST == 128U) {
                    const uint32_t w0 = (c * 3U) >> 2U;
                    const uint32_t w1 = (c * 3U + 2U) >> 2U;
                    const uint32_t perm = col_extract_perm_raw(c);
                    const uint32_t kr0 = kg * 4U;
                    const uint32_t v0 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 0U][0]), w0, w1, perm);
                    const uint32_t v1 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 1U][0]), w0, w1, perm);
                    const uint32_t v2 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 2U][0]), w0, w1, perm);
                    const uint32_t v3 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 3U][0]), w0, w1, perm);
                    uint32_t wp0, wp1, wp2;
                    pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                    sW0[warp_id][c][sw] = wp0;
                    sW1[warp_id][c][sw] = wp1;
                    sW2[warp_id][c][sw] = wp2;
                } else {
                    if (kg < 4U) {
                        const uint32_t w0 = (c * 3U) >> 2U;
                        const uint32_t w1 = (c * 3U + 2U) >> 2U;
                        const uint32_t perm = col_extract_perm_raw(c);
                        const uint32_t kr0 = kg * 4U;
                        const uint32_t v0 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 0U][0]), w0, w1, perm);
                        const uint32_t v1 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 1U][0]), w0, w1, perm);
                        const uint32_t v2 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 2U][0]), w0, w1, perm);
                        const uint32_t v3 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 3U][0]), w0, w1, perm);
                        uint32_t wp0, wp1, wp2;
                        pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                        sW0[warp_id][c][sw] = wp0;
                        sW1[warp_id][c][sw] = wp1;
                        sW2[warp_id][c][sw] = wp2;
                    } else {
                        sW0[warp_id][c][sw] = 0U;
                        sW1[warp_id][c][sw] = 0U;
                        sW2[warp_id][c][sw] = 0U;
                    }
                }
            }
            __syncwarp();

            const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            const uint4 vx0 = r0_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            const uint4 vx1 = r1_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t1_glob) * D_CONST + k0 + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            pack_4i32_to_3planes(vx0, a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(vx1, a0_1, a1_1, a2_1);
            if constexpr (D_CONST == 128U) {
                const uint4 vx2 = r0_valid
                                      ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                      : make_uint4(0U, 0U, 0U, 0U);
                const uint4 vx3 = r1_valid
                                      ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t1_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                      : make_uint4(0U, 0U, 0U, 0U);
                pack_4i32_to_3planes(vx2, a0_2, a1_2, a2_2);
                pack_4i32_to_3planes(vx3, a0_3, a1_3, a2_3);
            } else {
                a0_2 = 0U; a1_2 = 0U; a2_2 = 0U;
                a0_3 = 0U; a1_3 = 0U; a2_3 = 0U;
            }

            #pragma unroll
            for (uint32_t sl = 0U; sl < 2U; ++sl) {
                const uint32_t cb = sl * 8U + g_id;
                const uint32_t sw0 = sw_swizzle(cb, t_grp);
                const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
                diag[sl].mma_3x3(
                    a0_0, a0_1, a0_2, a0_3,
                    a1_0, a1_1, a1_2, a1_3,
                    a2_0, a2_1, a2_2, a2_3,
                    sW0[warp_id][cb][sw0], sW0[warp_id][cb][sw1],
                    sW1[warp_id][cb][sw0], sW1[warp_id][cb][sw1],
                    sW2[warp_id][cb][sw0], sW2[warp_id][cb][sw1]);
            }

            if (++since_flush == 256U) {
                diag[0].flush_to(acc64[0]);
                diag[1].flush_to(acc64[1]);
                since_flush = 0U;
            }
            __syncwarp();
        }
        if (since_flush > 0U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
        }
    }

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t c0 = sl * 8U + t_grp * 2U;
        sRed[warp_id][g_id][c0]           = acc64[sl][0];
        sRed[warp_id][g_id][c0 + 1U]      = acc64[sl][1];
        sRed[warp_id][g_id + 8U][c0]      = acc64[sl][2];
        sRed[warp_id][g_id + 8U][c0 + 1U] = acc64[sl][3];
    }
    __syncthreads();

    const uint32_t d_drawer = dst_lin[u];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const int32_t* beta_u = beta + static_cast<size_t>(u) * D_CONST;
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    const uint32_t total_out = rows_active * 16U;
    for (uint32_t idx = tid; idx < total_out; idx += 128U) {
        const uint32_t r = idx >> 4U;
        const uint32_t c_loc = idx & 15U;
        const uint32_t cc = c_base + c_loc;
        const uint32_t t = t_start + t_tile + r;
        const int64_t total_acc = sRed[0][r][c_loc] + sRed[1][r][c_loc] + sRed[2][r][c_loc] + sRed[3][r][c_loc];
        const int32_t q = sat_round_shift12(total_acc);
        const int32_t bv = beta_u[cc];
        const int32_t rv = X[(static_cast<size_t>(s_res) * stride_T + t) * D_CONST + cc];
        const int32_t out_val = static_cast<int32_t>(clamp_int24(
            static_cast<int64_t>(q) + static_cast<int64_t>(bv) + r_en * static_cast<int64_t>(rv)));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (s_idx + r) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
        } else {
            X[(static_cast<size_t>(d_drawer) * stride_T + t) * D_CONST + cc] = out_val;
            if (acc_out_opt != nullptr) {
                acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = total_acc;
            }
        }
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t = t_start + t_tile + r;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < 16U) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t sx = lin_mm_src_x[p];
                const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
                for (uint32_t k = 0U; k < D_CONST; ++k) {
                    acc += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t) * D_CONST + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + cc) * 3ULL));
                }
            }
            const int32_t q = sat_round_shift12(acc);
            const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D_CONST + cc];
            const int32_t out_val = static_cast<int32_t>(clamp_int24(
                static_cast<int64_t>(q) + static_cast<int64_t>(bv) + static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv)));
            if (idle_sink_opt != nullptr) {
                const uint32_t bucket = (s_idx + r) & (IDLE_SINK_BUCKETS - 1U);
                atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
            } else {
                X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D_CONST + cc] = out_val;
                if (acc_out_opt != nullptr) {
                    const uint32_t out_slot = acc_index_by_u ? u : s_idx;
                    acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
                }
            }
        }
    }
#endif
}

// Upgraded Wave RMSNorm using warp-shuffle reduction (2 barriers instead of 8!)
__global__ void kernel_wave_rmsnorm(
    const uint32_t* __restrict__ norm_groups,
    uint32_t num_groups,
    const uint32_t* __restrict__ norm_grp_offsets,
    const uint32_t* __restrict__ norm_grp_slots,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ dst_norm,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ gamma,
    const uint64_t* __restrict__ eps_scaled,
    const uint64_t* __restrict__ num_scale,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t g_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (g_idx >= num_groups || t_rel >= t_count || c >= D) return;

    __shared__ uint64_t s_warp[4];
    __shared__ uint64_t s_rinv;

    const uint32_t g = norm_groups[g_idx];
    const uint32_t t = t_start + t_rel;
    const uint32_t p0 = norm_grp_offsets[g];
    const uint32_t p1 = norm_grp_offsets[g + 1U];

    uint64_t local_sq = 0ULL;
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t su = norm_grp_slots[p];
        const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
        const int64_t v = vc ? static_cast<int64_t>(X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c]) : 0LL;
        local_sq += static_cast<uint64_t>(v * v);
    }

    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        }
        if (lane == 0U) s_warp[wid] = local_sq;
        __syncthreads();
        if (c == 0U) {
            const uint64_t sq_total = eps_scaled[g] + s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            const uint64_t sigma = isqrt_u64(sq_total);
            s_rinv = (num_scale[g] + (sigma >> 1ULL)) / sigma;
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0x0000ffffu, local_sq, off, 16);
        }
        if (c == 0U) {
            const uint64_t sq_total = eps_scaled[g] + local_sq;
            const uint64_t sigma = isqrt_u64(sq_total);
            s_rinv = (num_scale[g] + (sigma >> 1ULL)) / sigma;
        }
    }
    __syncthreads();

    const int64_t r_inv_g = static_cast<int64_t>(s_rinv);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t su = norm_grp_slots[p];
        const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
        const int64_t u_eff = vc ? static_cast<int64_t>(X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c]) : 0LL;
        const int32_t n_mid = sat_round_shift12(u_eff * r_inv_g);
        const int32_t y_out = sat_round_shift12(static_cast<int64_t>(n_mid) * static_cast<int64_t>(gamma[static_cast<size_t>(su) * D + c]));
        X[(static_cast<size_t>(dst_norm[su]) * stride_T + t) * D + c] = y_out;
    }
}

__global__ void kernel_wave_rope(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ dst_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ Omega,
    const int32_t*  __restrict__ cos_lut,
    const int32_t*  __restrict__ sin_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t m_i = threadIdx.x;
    const uint32_t half = D >> 1U;
    if (s_idx >= num_slots || t_rel >= t_count || m_i >= half) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const uint64_t phase = static_cast<uint64_t>(t) * static_cast<uint64_t>(Omega[static_cast<size_t>(u) * half + m_i]);
    const uint32_t phi = static_cast<uint32_t>((phase >> 16ULL) & 0xFFFFULL);
    const int64_t amp = static_cast<int64_t>(rope_amp[u]);
    const int32_t c_rot = sat_round_shift12(static_cast<int64_t>(cos_lut[phi]) * amp);
    const int32_t s_rot = sat_round_shift12(static_cast<int64_t>(sin_lut[phi]) * amp);

    const size_t src_off = (static_cast<size_t>(src_rope[u]) * stride_T + t) * D + 2U * m_i;
    const size_t dst_off = (static_cast<size_t>(dst_rope[u]) * stride_T + t) * D + 2U * m_i;
    const int2 uv = *reinterpret_cast<const int2*>(&X[src_off]);
    const int64_t ue = static_cast<int64_t>(uv.x);
    const int64_t uo = static_cast<int64_t>(uv.y);
    *reinterpret_cast<int2*>(&X[dst_off]) = make_int2(
        sat_round_shift12(ue * c_rot - uo * s_rot),
        sat_round_shift12(ue * s_rot + uo * c_rot));
}

__global__ void kernel_wave_swiglu(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const uint32_t* __restrict__ dst_swiglu,
    const int32_t*  __restrict__ silu_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = t_start + t_rel;
    const int32_t ug = X[(static_cast<size_t>(src_gate[u]) * stride_T + t) * D + c];
    const int32_t vu = X[(static_cast<size_t>(src_up[u]) * stride_T + t) * D + c];
    const int32_t ss = dev_lookup_silu(silu_lut, ug);
    X[(static_cast<size_t>(dst_swiglu[u]) * stride_T + t) * D + c] =
        sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(vu));
}

// Multi-Warp Parallel Wave Attention (ZERO __syncthreads() inside the j loop!):
// - D=128: 8 warps (256 threads), each warp handles distinct j in parallel with int4 coalesced K/V loads
//          and 5-step __shfl_down_sync reduction. Caches s_scores[1024] when t < 1024 to skip Pass 2 Q*K!
// - D=16:  8 sub-warps of 16 threads (128 threads), 4-step half-warp __shfl_down_sync reduction.
// Strictly preserves G8 oblivious full-causal [0..t] scan independent of private W_swa[h].
template <uint32_t D_CONST>
__global__ void kernel_wave_attn_fast(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ dst_O,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X) {
    constexpr uint32_t NW = 8U;  // 8 warps (D=128 -> 256 threads) or 8 sub-warps (D=16 -> 128 threads)
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    if (s_idx >= num_slots || t_rel >= t_count) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t h = slots[s_idx];
    const uint32_t t = t_start + t_rel;

    alignas(16) __shared__ int32_t s_qhat[D_CONST];
    alignas(16) __shared__ int64_t s_scores[1024];
    alignas(16) __shared__ int64_t s_acc[NW][D_CONST];
    __shared__ int64_t s_wmax[NW];
    __shared__ int64_t s_wzsum[NW];
    __shared__ int64_t s_mmax;
    __shared__ int64_t s_ztotal;

    if (tid < D_CONST) {
        const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * stride_T + t) * D_CONST + tid];
        s_qhat[tid] = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    }
    __syncthreads();

    const uint32_t w_swa = W_swa[h];
    const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * stride_T * D_CONST;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * stride_T * D_CONST;
    const bool cache_scores = (t < 1024U);

    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;    // 0..7
        const uint32_t lane = tid & 31U;   // 0..31
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = wid; j <= t; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                const bool in_win = (j >= j_win_start);
                if (in_win && sc > w_max) w_max = sc;
            }
        }
        if (lane == 0U) s_wmax[wid] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
                int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                            + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                            + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                            + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
            const int64_t u_diff = in_win * (m_max - sc);
            const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
            if (lane == 0U) z_part += ew;
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ew * static_cast<int64_t>(vj.x);
            a1 += ew * static_cast<int64_t>(vj.y);
            a2 += ew * static_cast<int64_t>(vj.z);
            a3 += ew * static_cast<int64_t>(vj.w);
        }
        if (lane == 0U) s_wzsum[wid] = z_part;
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 128U) {
            int64_t acc_c = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * 128ULL + tid] =
                static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
        }
    } else {
        // D_CONST == 16: 8 sub-warps of 16 threads (128 threads total)
        const uint32_t sw = tid >> 4U;     // 0..7
        const uint32_t c = tid & 15U;      // 0..15
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                const bool in_win = (j >= j_win_start);
                if (in_win && sc > w_max) w_max = sc;
            }
        }
        if (c == 0U) s_wmax[sw] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(hmask, dot, off, 16);
                }
                dot = __shfl_sync(hmask, dot, 0, 16);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
            const int64_t u_diff = in_win * (m_max - sc);
            const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
            if (c == 0U) z_part += ew;
            acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        if (c == 0U) s_wzsum[sw] = z_part;
        s_acc[sw][c] = acc_c;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 16U) {
            int64_t acc_tot = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_tot += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_tot + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * 16ULL + tid] =
                static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
        }
    }
}

// Constant-work idle Attention complement matching kernel_wave_attn_fast work per head (G8 closure).
template <uint32_t D_CONST>
__global__ void kernel_idle_attn_complement_fast(
    uint32_t num_idle_heads,
    uint32_t T,
    const int32_t* __restrict__ exp18_lut,
    const int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink) {
    constexpr uint32_t NW = 8U;
    const uint32_t t = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    if (h_idx >= num_idle_heads || t >= T) return;

    const uint32_t tid = threadIdx.x;

    alignas(16) __shared__ int32_t s_qhat[D_CONST];
    alignas(16) __shared__ int64_t s_scores[1024];
    alignas(16) __shared__ int64_t s_acc[NW][D_CONST];
    __shared__ int64_t s_wmax[NW];
    __shared__ int64_t s_wzsum[NW];
    __shared__ int64_t s_mmax;
    __shared__ int64_t s_ztotal;

    if (tid < D_CONST) {
        s_qhat[tid] = X[static_cast<size_t>(t) * D_CONST + tid];
    }
    __syncthreads();

    const int32_t* k_base = X;  // drawer 0 (all zeros)
    const int32_t* v_base = X;
    const bool cache_scores = (t < 1024U);

    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = wid; j <= t; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                if (sc > w_max) w_max = sc;
            }
        }
        if (lane == 0U) s_wmax[wid] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
                int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                            + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                            + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                            + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t ew = static_cast<int64_t>(dev_lookup_exp18(exp18_lut, m_max - sc));
            if (lane == 0U) z_part += ew;
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ew * static_cast<int64_t>(vj.x);
            a1 += ew * static_cast<int64_t>(vj.y);
            a2 += ew * static_cast<int64_t>(vj.z);
            a3 += ew * static_cast<int64_t>(vj.w);
        }
        if (lane == 0U) s_wzsum[wid] = z_part;
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 128U) {
            int64_t acc_c = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            const int32_t out_val = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
            const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink[static_cast<size_t>(bucket) * 128ULL + tid], static_cast<unsigned int>(out_val));
        }
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                if (sc > w_max) w_max = sc;
            }
        }
        if (c == 0U) s_wmax[sw] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(hmask, dot, off, 16);
                }
                dot = __shfl_sync(hmask, dot, 0, 16);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t ew = static_cast<int64_t>(dev_lookup_exp18(exp18_lut, m_max - sc));
            if (c == 0U) z_part += ew;
            acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        if (c == 0U) s_wzsum[sw] = z_part;
        s_acc[sw][c] = acc_c;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 16U) {
            int64_t acc_tot = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_tot += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_tot + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            const int32_t out_val = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
            const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink[static_cast<size_t>(bucket) * 16ULL + tid], static_cast<unsigned int>(out_val));
        }
    }
}

// Fused single-pass logits gather + per-block greedy argmax (Stage 1 of 2-stage parallel argmax)
__global__ void kernel_gather_logits_and_block_argmax(
    const int32_t* __restrict__ X,
    const uint8_t* __restrict__ valid_vocab,
    uint32_t s_logit_base,
    uint32_t B_V,
    uint32_t t,
    uint32_t stride_T,
    uint32_t D,
    uint32_t V_pad,
    int32_t*  __restrict__ out_logits,
    int64_t*  __restrict__ block_best_val,
    uint32_t* __restrict__ block_best_id) {
    const uint32_t b = blockIdx.x;
    const uint32_t c = threadIdx.x;
    if (b >= B_V || c >= D) return;

    const uint32_t v = b * D + c;
    const int32_t val = X[(static_cast<size_t>(s_logit_base + b) * stride_T + t) * D + c];
    out_logits[v] = val;

    int64_t bv = (valid_vocab[v] == 1U) ? static_cast<int64_t>(val) : INT64_MIN;
    uint32_t bi = (valid_vocab[v] == 1U) ? v : V_pad;

    __shared__ int64_t  s_val[4];
    __shared__ uint32_t s_id[4];

    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int64_t ov = __shfl_down_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi < V_pad && (bi == V_pad || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            s_val[wid] = bv;
            s_id[wid] = bi;
        }
        __syncthreads();
        if (c == 0U) {
            int64_t rv = s_val[0];
            uint32_t ri = s_id[0];
            #pragma unroll
            for (uint32_t w = 1U; w < 4U; ++w) {
                const uint32_t oi = s_id[w];
                const int64_t ov = s_val[w];
                if (oi < V_pad && (ri == V_pad || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            block_best_val[b] = rv;
            block_best_id[b] = ri;
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const int64_t ov = __shfl_down_sync(0x0000ffffu, bv, off, 16);
            const uint32_t oi = __shfl_down_sync(0x0000ffffu, bi, off, 16);
            if (oi < V_pad && (bi == V_pad || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (c == 0U) {
            block_best_val[b] = bv;
            block_best_id[b] = bi;
        }
    }
}

// Stage 2: Finalize greedy argmax across B_V block winners and optionally write d_tok_ids[next_t]
__global__ void kernel_reduce_block_argmax(
    const int64_t*  __restrict__ block_best_val,
    const uint32_t* __restrict__ block_best_id,
    uint32_t B_V,
    uint32_t V_pad,
    uint32_t* __restrict__ out_win_id,
    uint32_t* __restrict__ tok_ids_opt,
    uint32_t next_t,
    uint32_t max_seq_len) {
    const uint32_t tid = threadIdx.x;
    int64_t best_v = INT64_MIN;
    uint32_t best_i = V_pad;
    for (uint32_t b = tid; b < B_V; b += 256U) {
        const uint32_t oi = block_best_id[b];
        const int64_t ov = block_best_val[b];
        if (oi < V_pad && (best_i == V_pad || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int64_t ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (oi < V_pad && (best_i == V_pad || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ int64_t s_val[8];
    __shared__ uint32_t s_id[8];
    if ((tid & 31U) == 0U) {
        s_val[tid >> 5U] = best_v;
        s_id[tid >> 5U] = best_i;
    }
    __syncthreads();
    if (tid == 0U) {
        int64_t rv = s_val[0];
        uint32_t ri = s_id[0];
        #pragma unroll
        for (uint32_t w = 1U; w < 8U; ++w) {
            const uint32_t oi = s_id[w];
            const int64_t ov = s_val[w];
            if (oi < V_pad && (ri == V_pad || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        out_win_id[0] = ri;
        if (tok_ids_opt != nullptr && next_t < max_seq_len) {
            tok_ids_opt[next_t] = ri;
        }
    }
}

// ============================================================================
// 4. Branchless Full-Container Constant-Work Dense Witness Kernels (G8 Closure)
// ============================================================================

__global__ void kernel_dense_embed_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_emb_max,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ is_real_emb,
    const uint32_t* __restrict__ emb_base,
    const uint8_t*  __restrict__ W_packed,
    const uint32_t* __restrict__ q_tok,
    const uint32_t* __restrict__ r_tok,
    uint32_t* __restrict__ wid_emb,
    int32_t*  __restrict__ Y_emb) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_emb_max || t >= T || c >= D) return;

    __shared__ uint32_t s_row[96];
    const uint32_t we = emb_base[u] + is_real_emb[u] * q_tok[t];
    if (c == 0U) {
        wid_emb[static_cast<size_t>(u_loc) * T + t] = we;
    }
    const uint32_t n_words = (D * 3U) >> 2U;
    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(
        W_packed + (static_cast<size_t>(we) * D * D + static_cast<size_t>(r_tok[t]) * D) * 3ULL);
    if (c < n_words) {
        s_row[c] = row_ptr[c];
    }
    __syncthreads();
    Y_emb[(static_cast<size_t>(u_loc) * T + t) * D + c] = unpack_i24_from_row_u32_signed(s_row, c);
}

// GPU extraction of z_star[t] = X[s_logit_base + win[t]/D, t, win[t]%D]
__global__ void kernel_extract_z_star(
    const int32_t*  __restrict__ X,
    const uint32_t* __restrict__ win,
    uint32_t s_logit_base,
    uint32_t T,
    uint32_t D,
    int32_t* __restrict__ z_star) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const uint32_t wt = win[t];
    const uint32_t b = wt / D;
    const uint32_t c = wt - b * D;
    z_star[t] = X[(static_cast<size_t>(s_logit_base + b) * T + t) * D + c];
}

// Fused GPU Z_logit extraction + delta_greedy computation + atomic error flag (dg < 0)
// Grid: (B_V, t_count), Block: D threads (16 or 128)
__global__ void kernel_extract_z_logit_and_delta_greedy(
    const int32_t*  __restrict__ X,
    const uint8_t*  __restrict__ valid_vocab,
    const uint32_t* __restrict__ mu_chk,
    const uint32_t* __restrict__ win,
    const int32_t*  __restrict__ z_star,
    uint32_t s_logit_base,
    uint32_t B_V,
    uint32_t V_pad,
    uint32_t T,
    uint32_t t_offset,
    uint32_t t_count,
    uint32_t D,
    int32_t*  __restrict__ Z_logit_tile,
    int64_t*  __restrict__ delta_greedy_tile,
    unsigned int* __restrict__ greedy_err_flag) {
    const uint32_t b = blockIdx.x;
    const uint32_t t_loc = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (b >= B_V || t_loc >= t_count || c >= D) return;

    const uint32_t t = t_offset + t_loc;
    const uint32_t v = b * D + c;
    const int32_t zv = X[(static_cast<size_t>(s_logit_base + b) * T + t) * D + c];
    const size_t out_idx = static_cast<size_t>(t_loc) * V_pad + v;
    Z_logit_tile[out_idx] = zv;

    const int64_t m_chk = static_cast<int64_t>(mu_chk[t]) * static_cast<int64_t>(valid_vocab[v]);
    const int64_t i_tie = (v < win[t]) ? 1LL : 0LL;
    const int64_t dg = m_chk * (static_cast<int64_t>(z_star[t]) - static_cast<int64_t>(zv) - i_tie);
    if (dg < 0LL) {
        atomicExch(greedy_err_flag, 1U);
    }
    delta_greedy_tile[out_idx] = dg;
}

// Branchless full-container RMSNorm witness (warp-shuffle reduced, zero 7-barrier tree)
__global__ void kernel_dense_norm_init_grp(
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ eps_scaled,
    uint64_t* __restrict__ Sigma_grp_ext) {
    const uint64_t total = static_cast<uint64_t>(G_norm + NORM_GRP_SINK_BUCKETS) * T;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t g = static_cast<uint32_t>(idx / T);
    Sigma_grp_ext[idx] = (g < G_norm) ? eps_scaled[g] : 1ULL;
}

__global__ void kernel_dense_norm_slot_part(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_norm,
    uint32_t G_norm,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ is_real_norm,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ grp_id,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ U_norm,
    int32_t*  __restrict__ U_eff,
    uint64_t* __restrict__ sigma_part,
    uint64_t* __restrict__ Sigma_grp_ext) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_norm || t >= T || c >= D) return;

    __shared__ uint64_t s_warp[4];
    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t un = X[(static_cast<size_t>(src_norm[u]) * T + t) * D + c];
    const int32_t ue = static_cast<int32_t>(valid_norm_col[static_cast<size_t>(u) * D + c]) * un;
    U_norm[out_idx] = un;
    U_eff[out_idx] = ue;
    uint64_t sq = static_cast<uint64_t>(static_cast<int64_t>(ue) * static_cast<int64_t>(ue));

    uint64_t sp = 0ULL;
    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffffu, sq, off);
        }
        if (lane == 0U) s_warp[wid] = sq;
        __syncthreads();
        if (c == 0U) {
            sp = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0x0000ffffu, sq, off, 16);
        }
        if (c == 0U) {
            sp = sq;
        }
    }
    if (c == 0U) {
        sigma_part[static_cast<size_t>(u_loc) * T + t] = sp;
        const uint32_t g_dst = is_real_norm[u] ? grp_id[u] : (G_norm + (u & (NORM_GRP_SINK_BUCKETS - 1U)));
        const size_t gi = static_cast<size_t>(g_dst) * T + t;
        atomicAdd(reinterpret_cast<unsigned long long*>(&Sigma_grp_ext[gi]), static_cast<unsigned long long>(sp));
    }
}

__global__ void kernel_dense_norm_grp_inv(
    uint32_t g_offset,
    uint32_t g_count,
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ num_scale,
    const uint64_t* __restrict__ Sigma_grp_ext,
    uint64_t* __restrict__ sigma_grp,
    uint64_t* __restrict__ h_half,
    uint64_t* __restrict__ b_odd,
    uint64_t* __restrict__ r_inv_full,
    uint64_t* __restrict__ rem_inv) {
    const uint64_t loc_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_idx >= static_cast<uint64_t>(g_count) * T) return;
    const uint32_t g_loc = static_cast<uint32_t>(loc_idx / T);
    const uint32_t t = static_cast<uint32_t>(loc_idx - static_cast<uint64_t>(g_loc) * T);
    const uint32_t g = g_offset + g_loc;
    if (g >= G_norm) return;
    const uint64_t glob_idx = static_cast<uint64_t>(g) * T + t;
    const uint64_t sig = isqrt_u64(Sigma_grp_ext[glob_idx]);
    const uint64_t hh = sig >> 1ULL;
    const uint64_t bo = sig & 1ULL;
    const uint64_t num = num_scale[g] + hh;
    const uint64_t ri = num / sig;
    sigma_grp[loc_idx] = sig;
    h_half[loc_idx] = hh;
    b_odd[loc_idx] = bo;
    r_inv_full[glob_idx] = ri;
    rem_inv[loc_idx] = num - ri * sig;
}

__global__ void kernel_dense_norm_slot_out(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_norm,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ grp_id,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ gamma,
    const int32_t*  __restrict__ X,
    const uint64_t* __restrict__ r_inv,
    uint64_t* __restrict__ r_slot,
    int32_t*  __restrict__ N_mid,
    int32_t*  __restrict__ Y_norm) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_norm || t >= T || c >= D) return;

    const uint64_t ri = r_inv[static_cast<size_t>(grp_id[u]) * T + t];
    if (c == 0U) r_slot[static_cast<size_t>(u_loc) * T + t] = ri;
    const int32_t un = X[(static_cast<size_t>(src_norm[u]) * T + t) * D + c];
    const int32_t ue = static_cast<int32_t>(valid_norm_col[static_cast<size_t>(u) * D + c]) * un;
    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t nm = sat_round_shift12(static_cast<int64_t>(ue) * static_cast<int64_t>(ri));
    N_mid[out_idx] = nm;
    Y_norm[out_idx] = sat_round_shift12(static_cast<int64_t>(nm) * static_cast<int64_t>(gamma[static_cast<size_t>(u) * D + c]));
}

__global__ void kernel_dense_rope_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_rope,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ Omega,
    const int32_t*  __restrict__ cos_lut,
    const int32_t*  __restrict__ sin_lut,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ U_rope,
    uint32_t* __restrict__ q_rot,
    uint32_t* __restrict__ phi_rot,
    uint32_t* __restrict__ lo_rot,
    int32_t*  __restrict__ c_raw,
    int32_t*  __restrict__ s_raw,
    int32_t*  __restrict__ c_rot,
    int32_t*  __restrict__ s_rot,
    int32_t*  __restrict__ Y_rope) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t mi = threadIdx.x;
    const uint32_t half = D >> 1U;
    if (u_loc >= u_count || u >= B_rope || t >= T || mi >= half) return;

    const size_t h_idx = (static_cast<size_t>(u_loc) * T + t) * half + mi;
    const size_t d_idx = (static_cast<size_t>(u_loc) * T + t) * D + 2U * mi;
    const size_t x_idx = (static_cast<size_t>(src_rope[u]) * T + t) * D + 2U * mi;

    const int2 uv = *reinterpret_cast<const int2*>(&X[x_idx]);
    *reinterpret_cast<int2*>(&U_rope[d_idx]) = uv;

    const uint64_t ph = static_cast<uint64_t>(t) * static_cast<uint64_t>(Omega[static_cast<size_t>(u) * half + mi]);
    const uint32_t qr = static_cast<uint32_t>(ph >> 32ULL);
    const uint32_t pr = static_cast<uint32_t>((ph >> 16ULL) & 0xFFFFULL);
    const uint32_t lr = static_cast<uint32_t>(ph & 0xFFFFULL);
    const int32_t craw = cos_lut[pr];
    const int32_t sraw = sin_lut[pr];
    const int64_t amp = static_cast<int64_t>(rope_amp[u]);
    const int32_t crot = sat_round_shift12(static_cast<int64_t>(craw) * amp);
    const int32_t srot = sat_round_shift12(static_cast<int64_t>(sraw) * amp);

    q_rot[h_idx] = qr;
    phi_rot[h_idx] = pr;
    lo_rot[h_idx] = lr;
    c_raw[h_idx] = craw;
    s_raw[h_idx] = sraw;
    c_rot[h_idx] = crot;
    s_rot[h_idx] = srot;
    *reinterpret_cast<int2*>(&Y_rope[d_idx]) = make_int2(
        sat_round_shift12(static_cast<int64_t>(uv.x) * crot - static_cast<int64_t>(uv.y) * srot),
        sat_round_shift12(static_cast<int64_t>(uv.x) * srot + static_cast<int64_t>(uv.y) * crot));
}

__global__ void kernel_dense_swiglu_witness(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_swiglu,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const int32_t*  __restrict__ silu_lut,
    const int32_t*  __restrict__ X,
    int32_t* __restrict__ U_gate,
    int32_t* __restrict__ V_up,
    int32_t* __restrict__ S_silu,
    int32_t* __restrict__ Y_swiglu) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_swiglu || t >= T || c >= D) return;

    const size_t out_idx = (static_cast<size_t>(u_loc) * T + t) * D + c;
    const int32_t ug = X[(static_cast<size_t>(src_gate[u]) * T + t) * D + c];
    const int32_t vu = X[(static_cast<size_t>(src_up[u]) * T + t) * D + c];
    const int32_t ss = dev_lookup_silu(silu_lut, ug);
    U_gate[out_idx] = ug;
    V_up[out_idx] = vu;
    S_silu[out_idx] = ss;
    Y_swiglu[out_idx] = sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(vu));
}

// Multi-Warp Parallel Branchless Head-Tiled AttentionPool Witness (ONLY 4 __syncthreads() TOTAL!):
// - D=128: 8 warps (256 threads), parallel Q*K with int4 + warp shuffle, deterministic min-j tie-break,
//          256-thread 100% coalesced u_diff..E_attn materialization, parallel E*V with int4!
// - D=16:  8 sub-warps of 16 threads (128 threads), half-warp shuffle, 128-thread coalesced writes!
template <uint32_t D_CONST>
__global__ void kernel_dense_attn_witness_fast(
    uint32_t h_offset,
    uint32_t h_count,
    uint32_t B_attn,
    uint32_t T,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    const int32_t*  __restrict__ X,
    int32_t*  __restrict__ Q_attn,
    int32_t*  __restrict__ K_attn,
    int32_t*  __restrict__ V_attn,
    int32_t*  __restrict__ Q_hat,
    uint32_t* __restrict__ M_win,
    uint32_t* __restrict__ b_out,
    uint32_t* __restrict__ d_in,
    uint32_t* __restrict__ d_out,
    int64_t*  __restrict__ S_qk,
    int64_t*  __restrict__ r_qk,
    int64_t*  __restrict__ m_max,
    uint32_t* __restrict__ j_peak,
    int64_t*  __restrict__ u_diff,
    uint32_t* __restrict__ b_big,
    uint32_t* __restrict__ u_idx,
    int64_t*  __restrict__ d_big,
    uint32_t* __restrict__ raw_exp,
    uint32_t* __restrict__ m_keep,
    uint32_t* __restrict__ E_attn,
    int64_t*  __restrict__ Z_attn,
    int64_t*  __restrict__ Acc_attn,
    int32_t*  __restrict__ O_attn,
    uint64_t* __restrict__ rem_attn) {
    constexpr uint32_t NW = 8U;
    constexpr uint32_t BLK_THREADS = (D_CONST == 128U) ? 256U : 128U;
    const uint32_t t = blockIdx.x;
    const uint32_t h_loc = blockIdx.y;
    const uint32_t h = h_offset + h_loc;
    if (h_loc >= h_count || h >= B_attn || t >= T) return;

    const uint32_t tid = threadIdx.x;
    const size_t ht = static_cast<size_t>(h_loc) * T + t;
    const size_t tt_base = ht * T;

    alignas(16) __shared__ int32_t  s_qhat[D_CONST];
    alignas(16) __shared__ uint32_t s_ea[1024];
    alignas(16) __shared__ int64_t  s_acc[NW][D_CONST];
    __shared__ int64_t  s_best_sc[NW];
    __shared__ uint32_t s_best_j[NW];
    __shared__ int64_t  s_wzsum[NW];
    __shared__ int64_t  s_mmax;
    __shared__ int64_t  s_ztotal;

    if (tid < D_CONST) {
        const size_t td_idx = ht * D_CONST + tid;
        const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * T + t) * D_CONST + tid];
        const int32_t kv = X[(static_cast<size_t>(src_K[h]) * T + t) * D_CONST + tid];
        const int32_t vv = X[(static_cast<size_t>(src_V[h]) * T + t) * D_CONST + tid];
        const int32_t qh = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
        Q_attn[td_idx] = qv;
        K_attn[td_idx] = kv;
        V_attn[td_idx] = vv;
        Q_hat[td_idx] = qh;
        s_qhat[tid] = qh;
    }
    __syncthreads();  // Barrier 1

    const int64_t w_swa = static_cast<int64_t>(W_swa[h]);
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * T * D_CONST;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * T * D_CONST;

    // Pass 1: Parallel Q_hat * K across 8 warps / sub-warps (ZERO barriers inside loop!)
    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;

        for (uint32_t j = wid; j < T; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
                const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                const uint32_t bo = i_causal - mw;
                M_win[tt_base + j] = mw;
                b_out[tt_base + j] = bo;
                d_in[tt_base + j] = mw ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
                d_out[tt_base + j] = bo ? static_cast<uint32_t>(diff - w_swa) : 0U;

                const int64_t sqk = (dot + Q12_HALF) >> Q12_SHIFT;
                const int64_t rqk = (dot + Q12_HALF) - (sqk << Q12_SHIFT);
                S_qk[tt_base + j] = sqk;
                r_qk[tt_base + j] = rqk;
                if (mw == 1U && (sqk > best_sc || (sqk == best_sc && j < best_j))) {
                    best_sc = sqk;
                    best_j = j;
                }
            }
        }
        if (lane == 0U) {
            s_best_sc[wid] = best_sc;
            s_best_j[wid] = best_j;
        }
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;

        for (uint32_t j = sw; j < T; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
                const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                const uint32_t bo = i_causal - mw;
                M_win[tt_base + j] = mw;
                b_out[tt_base + j] = bo;
                d_in[tt_base + j] = mw ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
                d_out[tt_base + j] = bo ? static_cast<uint32_t>(diff - w_swa) : 0U;

                const int64_t sqk = (dot + Q12_HALF) >> Q12_SHIFT;
                const int64_t rqk = (dot + Q12_HALF) - (sqk << Q12_SHIFT);
                S_qk[tt_base + j] = sqk;
                r_qk[tt_base + j] = rqk;
                if (mw == 1U && (sqk > best_sc || (sqk == best_sc && j < best_j))) {
                    best_sc = sqk;
                    best_j = j;
                }
            }
        }
        if (c == 0U) {
            s_best_sc[sw] = best_sc;
            s_best_j[sw] = best_j;
        }
    }
    __syncthreads();  // Barrier 2

    if (tid == 0U) {
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;
        #pragma unroll
        for (uint32_t w = 0U; w < NW; ++w) {
            const int64_t sc = s_best_sc[w];
            const uint32_t j = s_best_j[w];
            if (j < T && (best_j == 0xFFFFFFFFU || sc > best_sc || (sc == best_sc && j < best_j))) {
                best_sc = sc;
                best_j = j;
            }
        }
        m_max[ht] = best_sc;
        j_peak[ht] = best_j;
        s_mmax = best_sc;
    }
    __syncthreads();  // Barrier 3

    const int64_t mm = s_mmax;
    const bool cache_ea = (T <= 1024U);

    // Pass 2A: 100% coalesced softmax witness materialization across ALL BLK_THREADS threads!
    int64_t t_zsum = 0LL;
    for (uint32_t j = tid; j < T; j += BLK_THREADS) {
        const uint32_t mw = M_win[tt_base + j];
        const int64_t ud = mw ? (mm - S_qk[tt_base + j]) : 0LL;
        const uint32_t bb = (ud >= 65536LL) ? 1U : 0U;
        const uint32_t ui = bb ? 0U : static_cast<uint32_t>(ud);
        const uint32_t rexp = static_cast<uint32_t>(exp18_lut[ui]);
        const uint32_t mk = mw * (1U - bb);
        const uint32_t ea = mk * rexp;
        u_diff[tt_base + j] = ud;
        b_big[tt_base + j] = bb;
        u_idx[tt_base + j] = ui;
        d_big[tt_base + j] = bb ? (ud - 65536LL) : 0LL;
        raw_exp[tt_base + j] = rexp;
        m_keep[tt_base + j] = mk;
        E_attn[tt_base + j] = ea;
        if (cache_ea) s_ea[j] = ea;
        t_zsum += static_cast<int64_t>(ea);
    }

    // Reduce t_zsum across physical 32-thread warps
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t_zsum += __shfl_down_sync(0xffffffffu, t_zsum, off);
    }
    if ((tid & 31U) == 0U) {
        s_wzsum[tid >> 5U] = t_zsum;
    }
    __syncthreads();  // Barrier 4

    constexpr uint32_t PHYS_WARPS = BLK_THREADS >> 5U;  // 8 (D=128) or 4 (D=16)
    if (tid == 0U) {
        int64_t zt = 0LL;
        #pragma unroll
        for (uint32_t w = 0U; w < PHYS_WARPS; ++w) zt += s_wzsum[w];
        Z_attn[ht] = zt;
        s_ztotal = zt;
    }

    // Pass 2B: Parallel E_attn * V across 8 warps / sub-warps with int4 coalesced V loads
    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j < T; j += NW) {
            const int64_t ea = static_cast<int64_t>(cache_ea ? s_ea[j] : E_attn[tt_base + j]);
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ea * static_cast<int64_t>(vj.x);
            a1 += ea * static_cast<int64_t>(vj.y);
            a2 += ea * static_cast<int64_t>(vj.z);
            a3 += ea * static_cast<int64_t>(vj.w);
        }
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j < T; j += NW) {
            const int64_t ea = static_cast<int64_t>(cache_ea ? s_ea[j] : E_attn[tt_base + j]);
            acc_c += ea * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        s_acc[sw][c] = acc_c;
    }
    __syncthreads();  // Barrier 5 (total 5 barriers independent of T!)

    if (tid < D_CONST) {
        int64_t acc_c = 0LL;
        #pragma unroll
        for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
        const size_t td_idx = ht * D_CONST + tid;
        const int64_t z_sum = s_ztotal;
        Acc_attn[td_idx] = acc_c;
        const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
        const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
        const uint64_t ot = num / denom;
        rem_attn[td_idx] = num - denom * ot;
        O_attn[td_idx] = static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
    }
}

}  // namespace

// ============================================================================
// 5. CudaVmEngine Implementation (Pipelined Streams + Reusable Pinned Staging)
// ============================================================================

bool cuda_vm_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

struct DeviceWave {
    DeviceBuf<uint32_t> emb_slots;
    DeviceBuf<uint32_t> lin_slots;
    DeviceBuf<uint32_t> norm_groups;
    DeviceBuf<uint32_t> rope_slots;
    DeviceBuf<uint32_t> swiglu_slots;
    DeviceBuf<uint32_t> attn_slots;
};

struct CudaVmEngine::Impl {
    const StaticModelBundle& model;
    const TokenizerSpec& tok;
    CompiledSchedule sched;
    uint32_t max_seq_len = 0;

    // Persistent host worker pool for parallel vector::resize() & pinned-to-host copies
    HostThreadPool host_pool;

    // Streams & events for overlapping GPU compute and pinned async D2H DMA
    cudaStream_t compute_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t  ev_comp_done[2] = {nullptr, nullptr};
    cudaEvent_t  ev_d2h_done[2] = {nullptr, nullptr};

    // Device LUTs (copied directly from PublicLuts::instance())
    DeviceBuf<int32_t> d_silu_lut;
    DeviceBuf<int32_t> d_exp18_lut;
    DeviceBuf<int32_t> d_cos_lut;
    DeviceBuf<int32_t> d_sin_lut;

    // Device tokenizer bitmaps
    DeviceBuf<uint8_t> d_valid_vocab;

    // Device static model tables
    DeviceBuf<uint8_t>  d_W_packed;
    DeviceBuf<uint32_t> d_is_real_emb, d_dst_emb, d_emb_base;
    DeviceBuf<uint32_t> d_lin_mm_offsets, d_lin_mm_src_x, d_lin_mm_wid;
    DeviceBuf<uint32_t> d_dst_lin, d_res_en, d_src_res;
    DeviceBuf<int32_t>  d_beta;
    DeviceBuf<uint32_t> d_norm_grp_offsets, d_norm_grp_slots;
    DeviceBuf<uint32_t> d_is_real_norm, d_src_norm, d_dst_norm, d_grp_id, d_valid_norm_col;
    DeviceBuf<int32_t>  d_gamma;
    DeviceBuf<uint64_t> d_eps_scaled, d_num_scale;
    DeviceBuf<uint32_t> d_src_rope, d_dst_rope, d_rope_amp, d_Omega;
    DeviceBuf<uint32_t> d_src_gate, d_src_up, d_dst_swiglu;
    DeviceBuf<uint32_t> d_src_Q, d_src_K, d_src_V, d_dst_O, d_q_scale, d_W_swa;

    // Device topological waves
    std::vector<DeviceWave> d_waves;

    // Constant-work idle complement descriptors (for G8 timing closure in run_batch_witness)
    uint32_t active_lin_count = 0;
    uint32_t idle_mm_count = 0;
    uint32_t idle_lin_slots_count = 0;
    uint32_t idle_attn_count = 0;
    DeviceBuf<uint32_t> d_idle_lin_slots;
    DeviceBuf<uint32_t> d_idle_mm_offsets;
    DeviceBuf<uint32_t> d_idle_mm_src_x;
    DeviceBuf<uint32_t> d_idle_mm_wid;
    DeviceBuf<uint32_t> d_idle_dst_lin;
    DeviceBuf<uint32_t> d_idle_res_en;
    DeviceBuf<uint32_t> d_idle_src_res;
    DeviceBuf<int32_t>  d_idle_beta;
    DeviceBuf<unsigned int> d_idle_sink;

    // Device activation bus X[S_cap, max_seq_len, D] & online decode scratch
    DeviceBuf<int32_t>  d_X;
    DeviceBuf<uint32_t> d_tok_ids;
    DeviceBuf<int32_t>  d_logits_row[2];
    DeviceBuf<int64_t>  d_blk_val;
    DeviceBuf<uint32_t> d_blk_id;
    DeviceBuf<uint32_t> d_win_id;
    PinnedBuf<uint32_t> h_pinned_win_id;
    PinnedBuf<int32_t>  h_pinned_logits[2];

    // Reusable per-witness small device metadata buffers
    DeviceBuf<uint32_t> d_qtok, d_rtok, d_mu_chk, d_win;
    DeviceBuf<int32_t>  d_z_star;
    DeviceBuf<unsigned int> d_greedy_err;
    PinnedBuf<unsigned int> h_pinned_greedy_err;

    // Reusable double-buffered contiguous GPU & pinned host staging pools (<= 256 MiB total VRAM!)
    DeviceBuf<uint8_t> d_stage[2];
    PinnedBuf<uint8_t> h_stage[2];

    // Cached resident Acc_lin (<= 512 MiB, freed when streaming > 512 MiB) & norm scratch (<= 16 MiB)
    // Total extra GPU scratch strictly bounded <= 784 MiB (< 1 GiB)!
    DeviceBuf<int64_t>  d_acc_lin_cache;
    DeviceBuf<uint64_t> d_sg_ext_cache;
    DeviceBuf<uint64_t> d_ri_cache;

    Impl(const StaticModelBundle& m, const TokenizerSpec& t, uint32_t max_seq)
        : model(m), tok(t), sched(CompiledSchedule::build(m)),
          max_seq_len(std::min<uint32_t>(max_seq, m.tier.T_max)) {
        if (max_seq_len < 2U) max_seq_len = 2U;
        if (!cuda_vm_available()) {
            throw std::runtime_error("No CUDA GPU device available");
        }

        AZKP_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        AZKP_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            AZKP_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_done[i], cudaEventDisableTiming));
            AZKP_CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h_done[i], cudaEventDisableTiming));
        }

        const auto& luts = PublicLuts::instance();
        std::vector<int32_t> h_silu(T_FN_SILU_SIZE);
        for (uint32_t i = 0; i < T_FN_SILU_SIZE; ++i) {
            h_silu[i] = luts.lookup_silu(static_cast<int32_t>(i) - 65536);
        }
        std::vector<int32_t> h_exp18(T_FN_EXP18_SIZE);
        std::vector<int32_t> h_cos(T_FN_COS_SIZE);
        std::vector<int32_t> h_sin(T_FN_SIN_SIZE);
        for (uint32_t i = 0; i < 65536U; ++i) {
            h_exp18[i] = luts.lookup_exp18(static_cast<int32_t>(i));
            h_cos[i] = luts.lookup_cos(i);
            h_sin[i] = luts.lookup_sin(i);
        }
        d_silu_lut.upload(h_silu);
        d_exp18_lut.upload(h_exp18);
        d_cos_lut.upload(h_cos);
        d_sin_lut.upload(h_sin);

        d_valid_vocab.upload(tok.valid_vocab);

        d_W_packed.upload(model.W_packed);
        d_is_real_emb.upload(model.is_real_emb);
        d_dst_emb.upload(model.dst_emb);
        d_emb_base.upload(model.emb_base);
        d_lin_mm_offsets.upload(sched.lin_mm_offsets);
        d_lin_mm_src_x.upload(sched.lin_mm_src_x);
        d_lin_mm_wid.upload(sched.lin_mm_wid);
        d_dst_lin.upload(model.dst_lin);
        d_res_en.upload(model.res_en);
        d_src_res.upload(model.src_res);
        d_beta.upload(model.beta);
        d_norm_grp_offsets.upload(sched.norm_grp_offsets);
        d_norm_grp_slots.upload(sched.norm_grp_slots);
        d_is_real_norm.upload(model.is_real_norm);
        d_src_norm.upload(model.src_norm);
        d_dst_norm.upload(model.dst_norm);
        d_grp_id.upload(model.grp_id);
        d_valid_norm_col.upload(model.valid_norm_col);
        d_gamma.upload(model.gamma);
        d_eps_scaled.upload(model.eps_scaled);
        d_num_scale.upload(model.num_scale);
        d_src_rope.upload(model.src_rope);
        d_dst_rope.upload(model.dst_rope);
        d_rope_amp.upload(model.rope_amp);
        d_Omega.upload(model.Omega);
        d_src_gate.upload(model.src_gate);
        d_src_up.upload(model.src_up);
        d_dst_swiglu.upload(model.dst_swiglu);
        d_src_Q.upload(model.src_Q);
        d_src_K.upload(model.src_K);
        d_src_V.upload(model.src_V);
        d_dst_O.upload(model.dst_O);
        d_q_scale.upload(model.q_scale);
        d_W_swa.upload(model.W_swa);

        d_waves.resize(sched.waves.size());
        for (size_t w = 0; w < sched.waves.size(); ++w) {
            d_waves[w].emb_slots.upload(sched.waves[w].emb_slots);
            d_waves[w].lin_slots.upload(sched.waves[w].lin_slots);
            d_waves[w].norm_groups.upload(sched.waves[w].norm_groups);
            d_waves[w].rope_slots.upload(sched.waves[w].rope_slots);
            d_waves[w].swiglu_slots.upload(sched.waves[w].swiglu_slots);
            d_waves[w].attn_slots.upload(sched.waves[w].attn_slots);
            active_lin_count += static_cast<uint32_t>(sched.waves[w].lin_slots.size());
        }

        // Precompute G8 constant-work idle complement descriptors
        const uint32_t active_mm = static_cast<uint32_t>(sched.lin_mm_wid.size());
        idle_mm_count = (model.tier.I_mm > active_mm) ? (model.tier.I_mm - active_mm) : 0U;
        if (idle_mm_count > 0U) {
            const uint32_t fanin_chunk = 16U;
            idle_lin_slots_count = (idle_mm_count + fanin_chunk - 1U) / fanin_chunk;
            std::vector<uint32_t> h_slots(idle_lin_slots_count);
            std::vector<uint32_t> h_off(idle_lin_slots_count + 1U, 0U);
            std::vector<uint32_t> h_sx(idle_mm_count, 0U);
            std::vector<uint32_t> h_wid(idle_mm_count);
            std::vector<uint32_t> h_dst(idle_lin_slots_count, 0U);
            std::vector<uint32_t> h_ren(idle_lin_slots_count, 0U);
            std::vector<uint32_t> h_sres(idle_lin_slots_count, 0U);
            std::vector<int32_t>  h_beta(static_cast<size_t>(idle_lin_slots_count) * model.tier.D, 0);
            for (uint32_t s = 0; s < idle_lin_slots_count; ++s) {
                h_slots[s] = s;
                h_off[s + 1U] = std::min<uint32_t>((s + 1U) * fanin_chunk, idle_mm_count);
            }
            uint32_t k = 0U;
            for (uint32_t i = 0; i < model.tier.I_mm && k < idle_mm_count; ++i) {
                if (model.is_real_mm[i] == 0U) {
                    h_wid[k++] = i % model.tier.R_cap;
                }
            }
            d_idle_lin_slots.upload(h_slots);
            d_idle_mm_offsets.upload(h_off);
            d_idle_mm_src_x.upload(h_sx);
            d_idle_mm_wid.upload(h_wid);
            d_idle_dst_lin.upload(h_dst);
            d_idle_res_en.upload(h_ren);
            d_idle_src_res.upload(h_sres);
            d_idle_beta.upload(h_beta);
        }
        uint32_t active_attn = 0U;
        for (uint32_t h = 0; h < model.tier.B_attn; ++h) active_attn += model.is_real_attn[h];
        idle_attn_count = (model.tier.B_attn > active_attn) ? (model.tier.B_attn - active_attn) : 0U;

        const size_t x_elems = static_cast<size_t>(model.tier.S_cap) * max_seq_len * model.tier.D;
        d_X.alloc(x_elems);
        d_X.zero();
        d_idle_sink.alloc(static_cast<size_t>(IDLE_SINK_BUCKETS) * model.tier.D);
        d_idle_sink.zero();
        d_tok_ids.alloc(max_seq_len);
        d_logits_row[0].alloc(tok.V_pad);
        d_logits_row[1].alloc(tok.V_pad);
        d_blk_val.alloc(tok.B_V);
        d_blk_id.alloc(tok.B_V);
        d_win_id.alloc(1);
        h_pinned_win_id.ensure(1);
        h_pinned_logits[0].ensure(tok.V_pad);
        h_pinned_logits[1].ensure(tok.V_pad);

        d_qtok.alloc(max_seq_len);
        d_rtok.alloc(max_seq_len);
        d_mu_chk.alloc(max_seq_len);
        d_win.alloc(max_seq_len);
        d_z_star.alloc(max_seq_len);
        d_greedy_err.alloc(1);
        h_pinned_greedy_err.ensure(1);
    }

    ~Impl() {
        if (compute_stream) cudaStreamSynchronize(compute_stream);
        if (d2h_stream) cudaStreamSynchronize(d2h_stream);
        for (int i = 0; i < 2; ++i) {
            if (ev_comp_done[i]) cudaEventDestroy(ev_comp_done[i]);
            if (ev_d2h_done[i]) cudaEventDestroy(ev_d2h_done[i]);
        }
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (d2h_stream) cudaStreamDestroy(d2h_stream);
    }

    void ensure_stage(size_t bytes_per_slot) {
        const size_t aligned = align_up_256(bytes_per_slot);
        if (aligned == 0) return;
        if (aligned > d_stage[0].count || aligned > h_stage[0].count) {
            AZKP_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            d_stage[0].ensure(aligned);
            d_stage[1].ensure(aligned);
            h_stage[0].ensure(aligned);
            h_stage[1].ensure(aligned);
        }
    }

    // Stream a large contiguous device array to host vector using double-buffered pinned staging + parallel memcpy
    void download_large_pinned(const void* dev_src, void* host_dst, size_t total_bytes, cudaEvent_t wait_ev = nullptr) {
        if (total_bytes == 0) return;
        const size_t chunk_cap = std::min<size_t>(total_bytes, STAGE_SLOT_CAP_BYTES);
        if (chunk_cap > h_stage[0].count) {
            AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            h_stage[0].ensure(chunk_cap);
            h_stage[1].ensure(chunk_cap);
        }
        if (wait_ev != nullptr) {
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, wait_ev, 0));
        }

        const auto* d_bytes = static_cast<const uint8_t*>(dev_src);
        auto* h_bytes = static_cast<uint8_t*>(host_dst);

        int prev_slot = -1;
        size_t prev_off = 0, prev_len = 0;
        int cur_slot = 0;

        for (size_t off = 0; off < total_bytes; off += chunk_cap) {
            const size_t len = std::min<size_t>(chunk_cap, total_bytes - off);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                h_stage[cur_slot].ptr, d_bytes + off, len, cudaMemcpyDeviceToHost, d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[cur_slot], d2h_stream));

            if (prev_slot >= 0) {
                AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[prev_slot]));
                host_pool.parallel_memcpy(h_bytes + prev_off, h_stage[prev_slot].ptr, prev_len);
            }
            prev_slot = cur_slot;
            prev_off = off;
            prev_len = len;
            cur_slot ^= 1;
        }
        if (prev_slot >= 0) {
            AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[prev_slot]));
            host_pool.parallel_memcpy(h_bytes + prev_off, h_stage[prev_slot].ptr, prev_len);
        }
    }

    void launch_linear_wave(
        const uint32_t* slots_ptr,
        uint32_t num_slots,
        const uint32_t* mm_offsets_ptr,
        const uint32_t* mm_src_x_ptr,
        const uint32_t* mm_wid_ptr,
        const uint32_t* dst_lin_ptr,
        const uint32_t* res_en_ptr,
        const uint32_t* src_res_ptr,
        const int32_t*  beta_ptr,
        uint32_t t_start,
        uint32_t t_count,
        uint32_t stride_T,
        CudaLinearKernelMode mode,
        unsigned int* idle_sink_opt,
        int64_t* acc_out_opt,
        uint32_t acc_index_by_u) {
        const uint32_t D = model.tier.D;
        const uint32_t col_tiles = (D == 128U) ? 8U : 1U;

        // Decode fast path (t_count == 1, non-witness): coalesced vectorized direct-ldg GEMV
        if (t_count == 1U && idle_sink_opt == nullptr && acc_out_opt == nullptr) {
            if (D == 128U) {
                kernel_wave_linear_gemv_vec<128U><<<num_slots * 16U, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, stride_T, d_X.ptr);
            } else {
                kernel_wave_linear_gemv_vec<16U><<<num_slots, 64, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, stride_T, d_X.ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (mode == CudaLinearKernelMode::PTX_IMMA_3X3) {
            if (t_count > 64U) {
                dim3 grid(num_slots * col_tiles, (t_count + 127U) / 128U);
                if (D == 128U) {
                    kernel_wave_linear_imma_batch<128U, 8U><<<grid, 256, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    kernel_wave_linear_imma_batch<16U, 8U><<<grid, 256, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            } else if (t_count > 16U) {
                dim3 grid(num_slots * col_tiles, (t_count + 63U) / 64U);
                if (D == 128U) {
                    kernel_wave_linear_imma_batch<128U, 4U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    kernel_wave_linear_imma_batch<16U, 4U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            } else {
                dim3 grid(num_slots * col_tiles, (t_count + 15U) / 16U);
                if (D == 128U) {
                    kernel_wave_linear_imma_m16<128U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    kernel_wave_linear_imma_m16<16U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            }
        } else {
            dim3 grid(num_slots * col_tiles, (t_count + 31U) / 32U);
            if (D == 128U) {
                kernel_wave_linear_scalar_tiled<128U><<<grid, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
            } else {
                kernel_wave_linear_scalar_tiled<16U><<<grid, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
            }
        }
        AZKP_CUDA_CHECK(cudaGetLastError());
    }

    void run_waves_range(
        uint32_t t_start,
        uint32_t t_count,
        uint32_t stride_T,
        CudaLinearKernelMode mode,
        int64_t* resident_acc_lin_opt = nullptr,
        std::vector<int64_t>* host_stream_acc_lin_opt = nullptr) {
        const uint32_t D = model.tier.D;
        const size_t slot_acc_bytes = static_cast<size_t>(stride_T) * D * sizeof(int64_t);
        uint32_t stream_s_batch = 0U;
        if (host_stream_acc_lin_opt != nullptr) {
            stream_s_batch = static_cast<uint32_t>(std::max<size_t>(1ULL, STAGE_SLOT_CAP_BYTES / std::max<size_t>(slot_acc_bytes, 1ULL)));
            ensure_stage(static_cast<size_t>(stream_s_batch) * slot_acc_bytes);
        }

        int stream_prev_slot = -1;
        size_t stream_prev_w = 0;
        uint32_t stream_prev_off = 0U, stream_prev_cnt = 0U;
        int stream_cur_slot = 0;

        auto drain_prev_acc = [&]() {
            if (stream_prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[stream_prev_slot]));
            const auto& h_slots = sched.waves[stream_prev_w].lin_slots;
            const auto* src_base = reinterpret_cast<const int64_t*>(h_stage[stream_prev_slot].ptr);
            const size_t row_elems = static_cast<size_t>(stride_T) * D;
            int64_t* dst_acc = host_stream_acc_lin_opt->data();
            const uint32_t off0 = stream_prev_off;
            host_pool.parallel_for(stream_prev_cnt, [&](size_t b, size_t e) {
                for (size_t sl = b; sl < e; ++sl) {
                    const uint32_t u = h_slots[off0 + sl];
                    std::memcpy(
                        dst_acc + static_cast<size_t>(u) * row_elems,
                        src_base + sl * row_elems,
                        row_elems * sizeof(int64_t));
                }
            });
            stream_prev_slot = -1;
        };

        for (size_t w = 0; w < d_waves.size(); ++w) {
            const auto& dw = d_waves[w];
            if (dw.emb_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.emb_slots.count));
                kernel_wave_embed<<<grid, D, 0, compute_stream>>>(
                    dw.emb_slots.ptr, static_cast<uint32_t>(dw.emb_slots.count),
                    d_dst_emb.ptr, d_emb_base.ptr, d_W_packed.ptr, d_tok_ids.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.lin_slots.count > 0) {
                if (host_stream_acc_lin_opt != nullptr) {
                    const uint32_t total_s = static_cast<uint32_t>(dw.lin_slots.count);
                    for (uint32_t s_off = 0U; s_off < total_s; s_off += stream_s_batch) {
                        const uint32_t s_cnt = std::min<uint32_t>(stream_s_batch, total_s - s_off);
                        // Ensure d_stage[stream_cur_slot] is free from previous D2H before compute writes it
                        if (stream_prev_slot == stream_cur_slot) {
                            drain_prev_acc();
                        }
                        AZKP_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_d2h_done[stream_cur_slot], 0));
                        launch_linear_wave(
                            dw.lin_slots.ptr + s_off, s_cnt,
                            d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                            d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr,
                            t_start, t_count, stride_T, mode, nullptr,
                            reinterpret_cast<int64_t*>(d_stage[stream_cur_slot].ptr), /*acc_index_by_u=*/0U);
                        AZKP_CUDA_CHECK(cudaEventRecord(ev_comp_done[stream_cur_slot], compute_stream));
                        AZKP_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, ev_comp_done[stream_cur_slot], 0));
                        AZKP_CUDA_CHECK(cudaMemcpyAsync(
                            h_stage[stream_cur_slot].ptr,
                            d_stage[stream_cur_slot].ptr,
                            static_cast<size_t>(s_cnt) * slot_acc_bytes,
                            cudaMemcpyDeviceToHost,
                            d2h_stream));
                        AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[stream_cur_slot], d2h_stream));

                        drain_prev_acc();
                        stream_prev_slot = stream_cur_slot;
                        stream_prev_w = w;
                        stream_prev_off = s_off;
                        stream_prev_cnt = s_cnt;
                        stream_cur_slot ^= 1;
                    }
                } else {
                    launch_linear_wave(
                        dw.lin_slots.ptr, static_cast<uint32_t>(dw.lin_slots.count),
                        d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                        d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr,
                        t_start, t_count, stride_T, mode, nullptr,
                        resident_acc_lin_opt, /*acc_index_by_u=*/1U);
                }
            }
            if (dw.norm_groups.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.norm_groups.count));
                kernel_wave_rmsnorm<<<grid, D, 0, compute_stream>>>(
                    dw.norm_groups.ptr, static_cast<uint32_t>(dw.norm_groups.count),
                    d_norm_grp_offsets.ptr, d_norm_grp_slots.ptr,
                    d_src_norm.ptr, d_dst_norm.ptr, d_valid_norm_col.ptr, d_gamma.ptr,
                    d_eps_scaled.ptr, d_num_scale.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.rope_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.rope_slots.count));
                kernel_wave_rope<<<grid, D / 2U, 0, compute_stream>>>(
                    dw.rope_slots.ptr, static_cast<uint32_t>(dw.rope_slots.count),
                    d_src_rope.ptr, d_dst_rope.ptr, d_rope_amp.ptr, d_Omega.ptr,
                    d_cos_lut.ptr, d_sin_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.swiglu_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.swiglu_slots.count));
                kernel_wave_swiglu<<<grid, D, 0, compute_stream>>>(
                    dw.swiglu_slots.ptr, static_cast<uint32_t>(dw.swiglu_slots.count),
                    d_src_gate.ptr, d_src_up.ptr, d_dst_swiglu.ptr, d_silu_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.attn_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.attn_slots.count));
                if (D == 128U) {
                    kernel_wave_attn_fast<128U><<<grid, 256, 0, compute_stream>>>(
                        dw.attn_slots.ptr, static_cast<uint32_t>(dw.attn_slots.count),
                        d_src_Q.ptr, d_src_K.ptr, d_src_V.ptr, d_dst_O.ptr,
                        d_q_scale.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                        t_start, t_count, stride_T, d_X.ptr);
                } else {
                    kernel_wave_attn_fast<16U><<<grid, 128, 0, compute_stream>>>(
                        dw.attn_slots.ptr, static_cast<uint32_t>(dw.attn_slots.count),
                        d_src_Q.ptr, d_src_K.ptr, d_src_V.ptr, d_dst_O.ptr,
                        d_q_scale.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                        t_start, t_count, stride_T, d_X.ptr);
                }
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
        }
        drain_prev_acc();
    }

    // Complementary constant-work idle execution so total forward work == exact container capacity (G8 closure)
    void run_idle_complement(uint32_t T, CudaLinearKernelMode mode, bool pad_stream_d2h_for_g8 = false) {
        const uint32_t D = model.tier.D;
        if (idle_lin_slots_count > 0U) {
            launch_linear_wave(
                d_idle_lin_slots.ptr, idle_lin_slots_count,
                d_idle_mm_offsets.ptr, d_idle_mm_src_x.ptr, d_idle_mm_wid.ptr,
                d_idle_dst_lin.ptr, d_idle_res_en.ptr, d_idle_src_res.ptr, d_idle_beta.ptr,
                0U, T, T, mode, d_idle_sink.ptr, nullptr, 0U);
        }
        if (idle_attn_count > 0U) {
            dim3 grid(T, idle_attn_count);
            if (D == 128U) {
                kernel_idle_attn_complement_fast<128U><<<grid, 256, 0, compute_stream>>>(
                    idle_attn_count, T, d_exp18_lut.ptr, d_X.ptr, d_idle_sink.ptr);
            } else {
                kernel_idle_attn_complement_fast<16U><<<grid, 128, 0, compute_stream>>>(
                    idle_attn_count, T, d_exp18_lut.ptr, d_X.ptr, d_idle_sink.ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());
        }
        // In Case 2 streaming Acc_lin mode (> 512 MiB), equalize total PCIe D2H volume to N_lin * T * D * 8
        if (pad_stream_d2h_for_g8 && model.tier.N_lin > active_lin_count) {
            const size_t idle_acc_bytes =
                static_cast<size_t>(model.tier.N_lin - active_lin_count) * T * D * sizeof(int64_t);
            const size_t chunk = std::min<size_t>(idle_acc_bytes, STAGE_SLOT_CAP_BYTES);
            ensure_stage(chunk);
            size_t rem = idle_acc_bytes;
            while (rem > 0) {
                const size_t step = std::min<size_t>(rem, chunk);
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    h_stage[0].ptr, d_stage[0].ptr, step, cudaMemcpyDeviceToHost, d2h_stream));
                rem -= step;
            }
        }
    }
};

CudaVmEngine::CudaVmEngine(const StaticModelBundle& model, const TokenizerSpec& tok, uint32_t max_seq_len)
    : impl_(std::make_unique<Impl>(model, tok, max_seq_len)) {}

CudaVmEngine::~CudaVmEngine() = default;

GenerationResult CudaVmEngine::generate_greedy(
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode) {
    auto& imp = *impl_;
    const auto& tier = imp.model.tier;
    imp.tok.validate_for_tier(tier);
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    const uint64_t p_len64 = static_cast<uint64_t>(prompt.size());
    if (p_len64 >= static_cast<uint64_t>(tier.T_max)) {
        throw std::invalid_argument("Prompt leaves zero generation budget under T_max");
    }
    const uint64_t required_total = std::min<uint64_t>(
        p_len64 + static_cast<uint64_t>(max_new_tokens), static_cast<uint64_t>(tier.T_max));
    if (required_total > static_cast<uint64_t>(imp.max_seq_len)) {
        throw std::invalid_argument("prompt_len + max_new_tokens exceeds CudaVmEngine max_seq_len");
    }
    const uint32_t p_len = static_cast<uint32_t>(p_len64);
    for (uint32_t tid : prompt) {
        if (tid >= imp.tok.V_tok || imp.tok.valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid prompt token ID");
        }
    }
    const uint32_t eff_budget = static_cast<uint32_t>(required_total - p_len64);
    const uint32_t D = tier.D;
    const uint32_t s_logit_base = tier.S_cap - imp.tok.B_V;

    // Only drawer 0 must be zero (all active drawers are SSA-written before read)
    AZKP_CUDA_CHECK(cudaMemsetAsync(
        imp.d_X.ptr, 0, static_cast<size_t>(imp.max_seq_len) * D * sizeof(int32_t), imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(
        imp.d_tok_ids.ptr, prompt.data(), p_len * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));

    GenerationResult res;
    res.response_tokens.reserve(eff_budget);
    res.checked_logits.resize(static_cast<size_t>(eff_budget) * imp.tok.V_pad);

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    const auto t_start = std::chrono::steady_clock::now();

    imp.run_waves_range(0U, p_len, imp.max_seq_len, mode);
    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    const auto t_prefill = std::chrono::steady_clock::now();

    uint32_t cur_t = p_len - 1U;
    int prev_lslot = -1;
    uint32_t prev_step = 0U;
    int cur_lslot = 0;

    auto drain_prev_logits = [&]() {
        if (prev_lslot < 0) return;
        AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_lslot]));
        std::memcpy(
            res.checked_logits.data() + static_cast<size_t>(prev_step) * imp.tok.V_pad,
            imp.h_pinned_logits[prev_lslot].ptr,
            imp.tok.V_pad * sizeof(int32_t));
        prev_lslot = -1;
    };

    for (uint32_t step = 0; step < eff_budget; ++step) {
        if (prev_lslot == cur_lslot) {
            drain_prev_logits();
        }
        AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_lslot], 0));
        kernel_gather_logits_and_block_argmax<<<imp.tok.B_V, D, 0, imp.compute_stream>>>(
            imp.d_X.ptr, imp.d_valid_vocab.ptr, s_logit_base, imp.tok.B_V, cur_t,
            imp.max_seq_len, D, imp.tok.V_pad,
            imp.d_logits_row[cur_lslot].ptr, imp.d_blk_val.ptr, imp.d_blk_id.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());

        const bool has_next = (step + 1U) < eff_budget;
        kernel_reduce_block_argmax<<<1, 256, 0, imp.compute_stream>>>(
            imp.d_blk_val.ptr, imp.d_blk_id.ptr, imp.tok.B_V, imp.tok.V_pad,
            imp.d_win_id.ptr, has_next ? imp.d_tok_ids.ptr : nullptr, cur_t + 1U, imp.max_seq_len);
        AZKP_CUDA_CHECK(cudaGetLastError());

        // Trigger async pinned D2H of logits on d2h_stream while compute_stream copies 4B win_id
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_lslot], imp.compute_stream));
        AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_lslot], 0));
        AZKP_CUDA_CHECK(cudaMemcpyAsync(
            imp.h_pinned_logits[cur_lslot].ptr,
            imp.d_logits_row[cur_lslot].ptr,
            imp.tok.V_pad * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            imp.d2h_stream));
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_lslot], imp.d2h_stream));

        AZKP_CUDA_CHECK(cudaMemcpyAsync(
            imp.h_pinned_win_id.ptr, imp.d_win_id.ptr, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, imp.compute_stream));
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));

        const uint32_t win_id = imp.h_pinned_win_id.ptr[0];
        res.response_tokens.push_back(win_id);

        const bool stop_now = (imp.tok.is_eos[win_id] == 1U || !has_next);
        if (!stop_now) {
            ++cur_t;
            // Launch next decode step IMMEDIATELY while draining previous step's logits on CPU!
            imp.run_waves_range(cur_t, 1U, imp.max_seq_len, mode);
        }
        drain_prev_logits();
        prev_lslot = cur_lslot;
        prev_step = step;
        cur_lslot ^= 1;

        if (stop_now) {
            break;
        }
    }

    drain_prev_logits();
    res.checked_logits.resize(res.response_tokens.size() * imp.tok.V_pad);

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
    const auto t_end = std::chrono::steady_clock::now();

    imp.tok.validate_online_io(prompt, res.response_tokens, max_new_tokens, tier);
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.tokens_per_sec = (res.total_ms > 0.0)
                             ? (static_cast<double>(res.response_tokens.size()) * 1000.0 / res.total_ms)
                             : 0.0;
    return res;
}

BatchWitnessBus CudaVmEngine::run_batch_witness(
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode,
    bool materialize_aux_tables) {
    auto& imp = *impl_;
    const auto& m = imp.model;
    const auto& tier = m.tier;
    const auto& tok = imp.tok;
    tok.validate_online_io(prompt, response, max_new_tokens, tier);

    const uint32_t D = tier.D;
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);
    const uint32_t T = sdims.T;
    if (T > imp.max_seq_len) {
        throw std::invalid_argument("Padded T exceeds CudaVmEngine max_seq_len");
    }

    BatchWitnessBus bus;
    bus.T = T;
    bus.K_pad = sdims.K_pad;
    bus.P_len = sdims.prompt_len;
    bus.R_len = sdims.response_len;
    bus.has_aux_tables = materialize_aux_tables;

    const uint32_t x0 = prompt[0];
    bus.tok.assign(T, x0);
    for (uint32_t i = 0; i < sdims.prompt_len; ++i) bus.tok[i] = prompt[i];
    for (uint32_t i = 0; i + 1U < sdims.response_len; ++i) bus.tok[sdims.prompt_len + i] = response[i];

    bus.q_tok.resize(T);
    bus.r_tok.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        bus.q_tok[t] = bus.tok[t] / D;
        bus.r_tok[t] = bus.tok[t] % D;
    }
    bus.mu_chk.assign(T, 0U);
    bus.win.assign(T, x0);
    for (uint32_t i = 0; i < sdims.response_len; ++i) {
        const uint32_t pos = sdims.prompt_len - 1U + i;
        bus.mu_chk[pos] = 1U;
        bus.win[pos] = response[i];
    }

    const size_t x_elems = static_cast<size_t>(tier.S_cap) * T * D;
    const size_t lin_elems = static_cast<size_t>(tier.N_lin) * T * D;
    const size_t acc_total_bytes = lin_elems * sizeof(int64_t);
    const bool use_resident_acc = materialize_aux_tables && (acc_total_bytes <= ACC_LIN_GPU_BUDGET_BYTES);
    const bool use_stream_acc = materialize_aux_tables && !use_resident_acc;

    // Upload tiny O(T) control metadata and zero only the active [S_cap, T, D] region of d_X
    AZKP_CUDA_CHECK(cudaMemsetAsync(imp.d_X.ptr, 0, x_elems * sizeof(int32_t), imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(imp.d_tok_ids.ptr, bus.tok.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(imp.d_qtok.ptr, bus.q_tok.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(imp.d_rtok.ptr, bus.r_tok.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(imp.d_mu_chk.ptr, bus.mu_chk.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(imp.d_win.ptr, bus.win.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemsetAsync(imp.d_greedy_err.ptr, 0, sizeof(unsigned int), imp.compute_stream));

    // Build THP-hinted parallel host vector allocation & 2 MiB chunk page-faulting list
    // (eliminates single-threaded 4 KiB page-fault bottleneck and overlaps with GPU forward pass!)
    auto run_parallel_bus_resizes = [&](bool skip_acc_lin) {
        std::vector<ParallelVecAlloc> allocs;
        allocs.reserve(56);
        add_vec_alloc(allocs, bus.X, x_elems);
        add_vec_alloc(allocs, bus.wid_emb, static_cast<size_t>(tier.B_emb_max) * T);
        add_vec_alloc(allocs, bus.Y_emb, static_cast<size_t>(tier.B_emb_max) * T * D);
        add_vec_alloc(allocs, bus.Z_logit, static_cast<size_t>(T) * tok.V_pad);
        add_vec_alloc(allocs, bus.z_star, T);
        add_vec_alloc(allocs, bus.delta_greedy, static_cast<size_t>(T) * tok.V_pad);
        if (materialize_aux_tables) {
            if (!skip_acc_lin) {
                add_vec_alloc(allocs, bus.Acc_lin, lin_elems);
            }
            add_vec_alloc(allocs, bus.Q_lin, lin_elems);
            add_vec_alloc(allocs, bus.Res_lin, lin_elems);
            add_vec_alloc(allocs, bus.Z_lin, lin_elems);
            add_vec_alloc(allocs, bus.Y_lin, lin_elems);

            const size_t norm_td = static_cast<size_t>(tier.B_norm) * T * D;
            const size_t norm_t  = static_cast<size_t>(tier.B_norm) * T;
            const size_t grp_t   = static_cast<size_t>(tier.G_norm) * T;
            add_vec_alloc(allocs, bus.U_norm, norm_td);
            add_vec_alloc(allocs, bus.U_eff, norm_td);
            add_vec_alloc(allocs, bus.sigma_part, norm_t);
            add_vec_alloc(allocs, bus.Sigma_grp, grp_t);
            add_vec_alloc(allocs, bus.sigma_grp, grp_t);
            add_vec_alloc(allocs, bus.h_half, grp_t);
            add_vec_alloc(allocs, bus.b_odd, grp_t);
            add_vec_alloc(allocs, bus.r_inv, grp_t);
            add_vec_alloc(allocs, bus.rem_inv, grp_t);
            add_vec_alloc(allocs, bus.r_slot, norm_t);
            add_vec_alloc(allocs, bus.N_mid, norm_td);
            add_vec_alloc(allocs, bus.Y_norm, norm_td);

            const size_t rope_td = static_cast<size_t>(tier.B_rope) * T * D;
            const size_t rope_h  = static_cast<size_t>(tier.B_rope) * T * (D / 2U);
            add_vec_alloc(allocs, bus.U_rope, rope_td);
            add_vec_alloc(allocs, bus.q_rot, rope_h);
            add_vec_alloc(allocs, bus.phi_rot, rope_h);
            add_vec_alloc(allocs, bus.lo_rot, rope_h);
            add_vec_alloc(allocs, bus.c_raw, rope_h);
            add_vec_alloc(allocs, bus.s_raw, rope_h);
            add_vec_alloc(allocs, bus.c_rot, rope_h);
            add_vec_alloc(allocs, bus.s_rot, rope_h);
            add_vec_alloc(allocs, bus.Y_rope, rope_td);

            const size_t swi_td = static_cast<size_t>(tier.B_swiglu) * T * D;
            add_vec_alloc(allocs, bus.U_gate, swi_td);
            add_vec_alloc(allocs, bus.V_up, swi_td);
            add_vec_alloc(allocs, bus.S_silu, swi_td);
            add_vec_alloc(allocs, bus.Y_swiglu, swi_td);

            const size_t attn_td = static_cast<size_t>(tier.B_attn) * T * D;
            const size_t attn_tt = static_cast<size_t>(tier.B_attn) * T * T;
            const size_t attn_t  = static_cast<size_t>(tier.B_attn) * T;
            add_vec_alloc(allocs, bus.Q_attn, attn_td);
            add_vec_alloc(allocs, bus.K_attn, attn_td);
            add_vec_alloc(allocs, bus.V_attn, attn_td);
            add_vec_alloc(allocs, bus.Q_hat, attn_td);
            add_vec_alloc(allocs, bus.M_win, attn_tt);
            add_vec_alloc(allocs, bus.b_out, attn_tt);
            add_vec_alloc(allocs, bus.d_in, attn_tt);
            add_vec_alloc(allocs, bus.d_out, attn_tt);
            add_vec_alloc(allocs, bus.S_qk, attn_tt);
            add_vec_alloc(allocs, bus.r_qk, attn_tt);
            add_vec_alloc(allocs, bus.m_max, attn_t);
            add_vec_alloc(allocs, bus.j_peak, attn_t);
            add_vec_alloc(allocs, bus.u_diff, attn_tt);
            add_vec_alloc(allocs, bus.b_big, attn_tt);
            add_vec_alloc(allocs, bus.u_idx, attn_tt);
            add_vec_alloc(allocs, bus.d_big, attn_tt);
            add_vec_alloc(allocs, bus.raw_exp, attn_tt);
            add_vec_alloc(allocs, bus.m_keep, attn_tt);
            add_vec_alloc(allocs, bus.E_attn, attn_tt);
            add_vec_alloc(allocs, bus.Z_attn, attn_t);
            add_vec_alloc(allocs, bus.Acc_attn, attn_td);
            add_vec_alloc(allocs, bus.O_attn, attn_td);
            add_vec_alloc(allocs, bus.rem_attn, attn_td);
        }
        execute_parallel_vec_allocs(imp.host_pool, allocs);
    };

    // Single-pass fused constant-work forward + Acc_lin capture (eliminates 2nd I_mm GEMM pass completely!)
    if (use_resident_acc) {
        imp.d_acc_lin_cache.ensure(lin_elems);
        AZKP_CUDA_CHECK(cudaMemsetAsync(imp.d_acc_lin_cache.ptr, 0, acc_total_bytes, imp.compute_stream));
        imp.run_waves_range(0U, T, T, mode, imp.d_acc_lin_cache.ptr, nullptr);
        imp.run_idle_complement(T, mode, false);
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        // Overlap ALL host BatchWitnessBus vector allocations & THP page-faulting with GPU forward pass!
        run_parallel_bus_resizes(/*skip_acc_lin=*/false);
    } else if (use_stream_acc) {
        // Large-T path (N_lin * T * D * 8 > 512 MiB): release resident Acc_lin cache so extra VRAM stays <= 256 MiB
        imp.d_acc_lin_cache.free();
        std::vector<ParallelVecAlloc> acc_alloc;
        acc_alloc.reserve(1);
        add_vec_alloc(acc_alloc, bus.Acc_lin, lin_elems);
        execute_parallel_vec_allocs(imp.host_pool, acc_alloc);
        imp.run_waves_range(0U, T, T, mode, nullptr, &bus.Acc_lin);
        imp.run_idle_complement(T, mode, /*pad_stream_d2h_for_g8=*/true);
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        run_parallel_bus_resizes(/*skip_acc_lin=*/true);
    } else {
        imp.run_waves_range(0U, T, T, mode, nullptr, nullptr);
        imp.run_idle_complement(T, mode, false);
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        run_parallel_bus_resizes(/*skip_acc_lin=*/false);
    }

    // Download X[0..S_cap-1, T, D] via double-buffered pinned staging (waits on ev_comp_done[0])
    imp.download_large_pinned(imp.d_X.ptr, bus.X.data(), x_elems * sizeof(int32_t), imp.ev_comp_done[0]);

    // If resident d_acc_lin_cache was captured on GPU, stream it via pinned staging!
    if (use_resident_acc) {
        imp.download_large_pinned(imp.d_acc_lin_cache.ptr, bus.Acc_lin.data(), acc_total_bytes);
    }

    // Pool 1A: Branchless full-container EmbedPool witness (contiguous double-buffered staging)
    {
        const size_t bytes_per_emb = static_cast<size_t>(T) * sizeof(uint32_t) +
                                     static_cast<size_t>(T) * D * sizeof(int32_t);
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 512ULL) / std::max<size_t>(bytes_per_emb, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_emb_max)));
        const size_t wid_bytes = align_up_256(static_cast<size_t>(u_batch) * T * sizeof(uint32_t));
        const size_t y_bytes = align_up_256(static_cast<size_t>(u_batch) * T * D * sizeof(int32_t));
        imp.ensure_stage(wid_bytes + y_bytes);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_emb = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            imp.host_pool.parallel_memcpy(
                bus.wid_emb.data() + static_cast<size_t>(prev_off) * T,
                hp,
                static_cast<size_t>(prev_cnt) * T * sizeof(uint32_t));
            imp.host_pool.parallel_memcpy(
                bus.Y_emb.data() + static_cast<size_t>(prev_off) * T * D,
                hp + wid_bytes,
                static_cast<size_t>(prev_cnt) * T * D * sizeof(int32_t));
            prev_slot = -1;
        };

        for (uint32_t u_off = 0U; u_off < tier.B_emb_max; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_emb_max - u_off);
            if (prev_slot == cur_slot) drain_emb();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;
            auto* d_wid_emb = reinterpret_cast<uint32_t*>(dp);
            auto* d_Y_emb = reinterpret_cast<int32_t*>(dp + wid_bytes);

            kernel_dense_embed_witness<<<dim3(T, u_cnt), D, 0, imp.compute_stream>>>(
                u_off, u_cnt, tier.B_emb_max, T, D, imp.d_is_real_emb.ptr, imp.d_emb_base.ptr,
                imp.d_W_packed.ptr, imp.d_qtok.ptr, imp.d_rtok.ptr, d_wid_emb, d_Y_emb);
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            const size_t copy_bytes = wid_bytes + static_cast<size_t>(u_cnt) * T * D * sizeof(int32_t);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_emb();
            prev_slot = cur_slot;
            prev_off = u_off;
            prev_cnt = u_cnt;
            cur_slot ^= 1;
        }
        drain_emb();
    }

    // Pool 1B: GPU Z_logit extraction + z_star + delta_greedy + atomic validation flag
    {
        const uint32_t s_logit_base = tier.S_cap - tok.B_V;
        kernel_extract_z_star<<<(T + 255U) / 256U, 256, 0, imp.compute_stream>>>(
            imp.d_X.ptr, imp.d_win.ptr, s_logit_base, T, D, imp.d_z_star.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());

        const size_t bytes_per_t = static_cast<size_t>(tok.V_pad) * (sizeof(int32_t) + sizeof(int64_t));
        const uint32_t t_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 512ULL) / std::max<size_t>(bytes_per_t, 1ULL),
            1ULL,
            static_cast<size_t>(T)));
        const size_t zl_bytes = align_up_256(static_cast<size_t>(t_batch) * tok.V_pad * sizeof(int32_t));
        const size_t dg_bytes = align_up_256(static_cast<size_t>(t_batch) * tok.V_pad * sizeof(int64_t));
        imp.ensure_stage(zl_bytes + dg_bytes);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_greedy = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const size_t elems = static_cast<size_t>(prev_cnt) * tok.V_pad;
            const size_t dst_off = static_cast<size_t>(prev_off) * tok.V_pad;
            imp.host_pool.parallel_memcpy(bus.Z_logit.data() + dst_off, hp, elems * sizeof(int32_t));
            imp.host_pool.parallel_memcpy(bus.delta_greedy.data() + dst_off, hp + zl_bytes, elems * sizeof(int64_t));
            prev_slot = -1;
        };

        for (uint32_t t_off = 0U; t_off < T; t_off += t_batch) {
            const uint32_t t_cnt = std::min<uint32_t>(t_batch, T - t_off);
            if (prev_slot == cur_slot) drain_greedy();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;
            auto* d_zl = reinterpret_cast<int32_t*>(dp);
            auto* d_dg = reinterpret_cast<int64_t*>(dp + zl_bytes);

            kernel_extract_z_logit_and_delta_greedy<<<dim3(tok.B_V, t_cnt), D, 0, imp.compute_stream>>>(
                imp.d_X.ptr, imp.d_valid_vocab.ptr, imp.d_mu_chk.ptr, imp.d_win.ptr, imp.d_z_star.ptr,
                s_logit_base, tok.B_V, tok.V_pad, T, t_off, t_cnt, D,
                d_zl, d_dg, imp.d_greedy_err.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            const size_t copy_bytes = zl_bytes + static_cast<size_t>(t_cnt) * tok.V_pad * sizeof(int64_t);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_greedy();
            prev_slot = cur_slot;
            prev_off = t_off;
            prev_cnt = t_cnt;
            cur_slot ^= 1;
        }
        drain_greedy();

        AZKP_CUDA_CHECK(cudaMemcpyAsync(
            bus.z_star.data(), imp.d_z_star.ptr, T * sizeof(int32_t), cudaMemcpyDeviceToHost, imp.compute_stream));
        AZKP_CUDA_CHECK(cudaMemcpyAsync(
            imp.h_pinned_greedy_err.ptr, imp.d_greedy_err.ptr, sizeof(unsigned int),
            cudaMemcpyDeviceToHost, imp.compute_stream));
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
        if (imp.h_pinned_greedy_err.ptr[0] != 0U) {
            throw std::runtime_error("Response violates greedy argmax/tie-break in CUDA batch witness");
        }
    }

    if (!materialize_aux_tables) {
        return bus;
    }

    // Pool 2 (LinearPool Epilogue): branchless parallel computation of Q_lin, Res_lin, Z_lin, Y_lin
    // directly from host-resident bus.Acc_lin and bus.X (ZERO second GEMM pass, ZERO PCIe round-trip,
    // ZERO extra GPU VRAM, 100% constant-work over ALL N_lin slots!).
    // Launched concurrently on CPU thread pool while GPU starts Pool 3A RMSNorm init!
    const size_t grp_t   = static_cast<size_t>(tier.G_norm) * T;
    const size_t grp_ext = static_cast<size_t>(tier.G_norm + NORM_GRP_SINK_BUCKETS) * T;
    imp.d_sg_ext_cache.ensure(grp_ext);
    uint64_t* const d_sg_ext_ptr = imp.d_sg_ext_cache.ptr;
    const uint32_t grp_ext_blocks = static_cast<uint32_t>((grp_ext + 255ULL) / 256ULL);
    kernel_dense_norm_init_grp<<<grp_ext_blocks, 256, 0, imp.compute_stream>>>(
        tier.G_norm, T, imp.d_eps_scaled.ptr, d_sg_ext_ptr);
    AZKP_CUDA_CHECK(cudaGetLastError());

    imp.host_pool.parallel_for(tier.N_lin, [&](size_t u_begin, size_t u_end) {
        for (size_t u = u_begin; u < u_end; ++u) {
            const int64_t re = static_cast<int64_t>(m.res_en[u]);
            const int32_t* __restrict__ beta_u = m.beta.data() + u * D;
            const int32_t* __restrict__ res_slot_base = bus.X.data() + static_cast<size_t>(m.src_res[u]) * T * D;
            const size_t u_base = u * T * D;
            const int64_t* __restrict__ acc_u = bus.Acc_lin.data() + u_base;
            int32_t* __restrict__ q_u = bus.Q_lin.data() + u_base;
            int32_t* __restrict__ res_u = bus.Res_lin.data() + u_base;
            int64_t* __restrict__ z_u = bus.Z_lin.data() + u_base;
            int32_t* __restrict__ y_u = bus.Y_lin.data() + u_base;
            for (uint32_t t = 0U; t < T; ++t) {
                const size_t td = static_cast<size_t>(t) * D;
                const int32_t* __restrict__ rsrc = res_slot_base + td;
                const int64_t* __restrict__ acc_row = acc_u + td;
                int32_t* __restrict__ q_row = q_u + td;
                int32_t* __restrict__ res_row = res_u + td;
                int64_t* __restrict__ z_row = z_u + td;
                int32_t* __restrict__ y_row = y_u + td;
                for (uint32_t c = 0U; c < D; ++c) {
                    const int32_t q = sat_round_shift12(acc_row[c]);
                    const int32_t rv = rsrc[c];
                    const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(beta_u[c]) +
                                      re * static_cast<int64_t>(rv);
                    q_row[c] = q;
                    res_row[c] = rv;
                    z_row[c] = z;
                    y_row[c] = static_cast<int32_t>(clamp_int24(z));
                }
            }
        }
    });

    // Pool 3A: RMSNorm (double-buffered contiguous staging, warp-shuffle slot_part)
    {
        const size_t slot_bytes = static_cast<size_t>(T) * D * 8ULL + static_cast<size_t>(T) * 8ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 1024ULL) / std::max<size_t>(slot_bytes, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_norm)));
        const size_t td_bytes = align_up_256(static_cast<size_t>(u_batch) * T * D * sizeof(int32_t));
        const size_t t8_bytes = align_up_256(static_cast<size_t>(u_batch) * T * sizeof(uint64_t));
        imp.ensure_stage(td_bytes * 2ULL + t8_bytes);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_norm_part = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const size_t cnt_td = static_cast<size_t>(prev_cnt) * T * D;
            const size_t cnt_t  = static_cast<size_t>(prev_cnt) * T;
            imp.host_pool.parallel_memcpy(bus.U_norm.data() + static_cast<size_t>(prev_off) * T * D, hp, cnt_td * sizeof(int32_t));
            imp.host_pool.parallel_memcpy(bus.U_eff.data() + static_cast<size_t>(prev_off) * T * D, hp + td_bytes, cnt_td * sizeof(int32_t));
            imp.host_pool.parallel_memcpy(bus.sigma_part.data() + static_cast<size_t>(prev_off) * T, hp + td_bytes * 2ULL, cnt_t * sizeof(uint64_t));
            prev_slot = -1;
        };

        for (uint32_t u_off = 0U; u_off < tier.B_norm; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_norm - u_off);
            if (prev_slot == cur_slot) drain_norm_part();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;
            auto* d_Un = reinterpret_cast<int32_t*>(dp);
            auto* d_Ue = reinterpret_cast<int32_t*>(dp + td_bytes);
            auto* d_sp = reinterpret_cast<uint64_t*>(dp + td_bytes * 2ULL);

            kernel_dense_norm_slot_part<<<dim3(T, u_cnt), D, 0, imp.compute_stream>>>(
                u_off, u_cnt, tier.B_norm, tier.G_norm, T, D, imp.d_is_real_norm.ptr, imp.d_src_norm.ptr,
                imp.d_grp_id.ptr, imp.d_valid_norm_col.ptr,
                imp.d_X.ptr, d_Un, d_Ue, d_sp, d_sg_ext_ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            const size_t copy_bytes = td_bytes * 2ULL + static_cast<size_t>(u_cnt) * T * sizeof(uint64_t);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_norm_part();
            prev_slot = cur_slot;
            prev_off = u_off;
            prev_cnt = u_cnt;
            cur_slot ^= 1;
        }
        drain_norm_part();

        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        imp.download_large_pinned(d_sg_ext_ptr, bus.Sigma_grp.data(), grp_t * sizeof(uint64_t), imp.ev_comp_done[0]);

        imp.d_ri_cache.ensure(grp_t);
        uint64_t* const d_ri_ptr = imp.d_ri_cache.ptr;
        {
            const size_t grp_bytes = static_cast<size_t>(T) * 32ULL;
            const uint32_t g_batch = static_cast<uint32_t>(std::clamp<size_t>(
                (STAGE_SLOT_CAP_BYTES - 1024ULL) / std::max<size_t>(grp_bytes, 1ULL),
                1ULL,
                static_cast<size_t>(tier.G_norm)));
            const size_t gt_bytes = align_up_256(static_cast<size_t>(g_batch) * T * sizeof(uint64_t));
            imp.ensure_stage(gt_bytes * 4ULL);

            int g_prev = -1;
            uint32_t g_poff = 0U, g_pcnt = 0U;
            int g_cur = 0;

            auto drain_grp = [&]() {
                if (g_prev < 0) return;
                AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[g_prev]));
                const uint8_t* hp = imp.h_stage[g_prev].ptr;
                const size_t off_gt = static_cast<size_t>(g_poff) * T;
                const size_t cnt_gt = static_cast<size_t>(g_pcnt) * T;
                imp.host_pool.parallel_memcpy(bus.sigma_grp.data() + off_gt, hp, cnt_gt * sizeof(uint64_t));
                imp.host_pool.parallel_memcpy(bus.h_half.data() + off_gt, hp + gt_bytes, cnt_gt * sizeof(uint64_t));
                imp.host_pool.parallel_memcpy(bus.b_odd.data() + off_gt, hp + gt_bytes * 2ULL, cnt_gt * sizeof(uint64_t));
                imp.host_pool.parallel_memcpy(bus.rem_inv.data() + off_gt, hp + gt_bytes * 3ULL, cnt_gt * sizeof(uint64_t));
                g_prev = -1;
            };

            for (uint32_t g_off = 0U; g_off < tier.G_norm; g_off += g_batch) {
                const uint32_t g_cnt = std::min<uint32_t>(g_batch, tier.G_norm - g_off);
                if (g_prev == g_cur) drain_grp();
                AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[g_cur], 0));
                uint8_t* dp = imp.d_stage[g_cur].ptr;
                auto* d_sg   = reinterpret_cast<uint64_t*>(dp);
                auto* d_hh   = reinterpret_cast<uint64_t*>(dp + gt_bytes);
                auto* d_bo   = reinterpret_cast<uint64_t*>(dp + gt_bytes * 2ULL);
                auto* d_remi = reinterpret_cast<uint64_t*>(dp + gt_bytes * 3ULL);

                const size_t cnt_gt = static_cast<size_t>(g_cnt) * T;
                const uint32_t grp_blocks = static_cast<uint32_t>((cnt_gt + 255ULL) / 256ULL);
                kernel_dense_norm_grp_inv<<<grp_blocks, 256, 0, imp.compute_stream>>>(
                    g_off, g_cnt, tier.G_norm, T, imp.d_num_scale.ptr, d_sg_ext_ptr,
                    d_sg, d_hh, d_bo, d_ri_ptr, d_remi);
                AZKP_CUDA_CHECK(cudaGetLastError());

                AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[g_cur], imp.compute_stream));
                AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[g_cur], 0));
                const size_t copy_bytes = gt_bytes * 3ULL + cnt_gt * sizeof(uint64_t);
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    imp.h_stage[g_cur].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
                AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[g_cur], imp.d2h_stream));

                drain_grp();
                g_prev = g_cur;
                g_poff = g_off;
                g_pcnt = g_cnt;
                g_cur ^= 1;
            }
            drain_grp();
        }
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        imp.download_large_pinned(d_ri_ptr, bus.r_inv.data(), grp_t * sizeof(uint64_t), imp.ev_comp_done[0]);

        {
            int n_prev = -1;
            uint32_t n_poff = 0U, n_pcnt = 0U;
            int n_cur = 0;

            auto drain_norm_out = [&]() {
                if (n_prev < 0) return;
                AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[n_prev]));
                const uint8_t* hp = imp.h_stage[n_prev].ptr;
                const size_t cnt_td = static_cast<size_t>(n_pcnt) * T * D;
                const size_t cnt_t  = static_cast<size_t>(n_pcnt) * T;
                imp.host_pool.parallel_memcpy(bus.N_mid.data() + static_cast<size_t>(n_poff) * T * D, hp, cnt_td * sizeof(int32_t));
                imp.host_pool.parallel_memcpy(bus.Y_norm.data() + static_cast<size_t>(n_poff) * T * D, hp + td_bytes, cnt_td * sizeof(int32_t));
                imp.host_pool.parallel_memcpy(bus.r_slot.data() + static_cast<size_t>(n_poff) * T, hp + td_bytes * 2ULL, cnt_t * sizeof(uint64_t));
                n_prev = -1;
            };

            for (uint32_t u_off = 0U; u_off < tier.B_norm; u_off += u_batch) {
                const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_norm - u_off);
                if (n_prev == n_cur) drain_norm_out();
                AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[n_cur], 0));
                uint8_t* dp = imp.d_stage[n_cur].ptr;
                auto* d_Nm = reinterpret_cast<int32_t*>(dp);
                auto* d_Yn = reinterpret_cast<int32_t*>(dp + td_bytes);
                auto* d_rs = reinterpret_cast<uint64_t*>(dp + td_bytes * 2ULL);

                kernel_dense_norm_slot_out<<<dim3(T, u_cnt), D, 0, imp.compute_stream>>>(
                    u_off, u_cnt, tier.B_norm, T, D, imp.d_src_norm.ptr, imp.d_grp_id.ptr,
                    imp.d_valid_norm_col.ptr, imp.d_gamma.ptr, imp.d_X.ptr,
                    d_ri_ptr, d_rs, d_Nm, d_Yn);
                AZKP_CUDA_CHECK(cudaGetLastError());

                AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[n_cur], imp.compute_stream));
                AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[n_cur], 0));
                const size_t copy_bytes = td_bytes * 2ULL + static_cast<size_t>(u_cnt) * T * sizeof(uint64_t);
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    imp.h_stage[n_cur].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
                AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[n_cur], imp.d2h_stream));

                drain_norm_out();
                n_prev = n_cur;
                n_poff = u_off;
                n_pcnt = u_cnt;
                n_cur ^= 1;
            }
            drain_norm_out();
        }
    }

    // Pool 3B: RoPE (double-buffered contiguous staging, single DMA per batch)
    {
        const uint32_t half = D / 2U;
        const size_t bytes_per_rope = static_cast<size_t>(T) * D * 8ULL + static_cast<size_t>(T) * half * 28ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 2560ULL) / std::max<size_t>(bytes_per_rope, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_rope)));
        const size_t td_b = align_up_256(static_cast<size_t>(u_batch) * T * D * sizeof(int32_t));
        const size_t h_b  = align_up_256(static_cast<size_t>(u_batch) * T * half * sizeof(uint32_t));
        const size_t slot_total = td_b * 2ULL + h_b * 7ULL;
        imp.ensure_stage(slot_total);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_rope = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const size_t off_td = static_cast<size_t>(prev_off) * T * D;
            const size_t off_h  = static_cast<size_t>(prev_off) * T * half;
            const size_t cnt_td = static_cast<size_t>(prev_cnt) * T * D;
            const size_t cnt_h  = static_cast<size_t>(prev_cnt) * T * half;
            std::vector<std::function<void()>> ctasks = {
                [&]() { std::memcpy(bus.U_rope.data() + off_td, hp + 0ULL, cnt_td * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.Y_rope.data() + off_td, hp + td_b, cnt_td * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.q_rot.data() + off_h,   hp + td_b * 2ULL + h_b * 0ULL, cnt_h * sizeof(uint32_t)); },
                [&]() { std::memcpy(bus.phi_rot.data() + off_h, hp + td_b * 2ULL + h_b * 1ULL, cnt_h * sizeof(uint32_t)); },
                [&]() { std::memcpy(bus.lo_rot.data() + off_h,  hp + td_b * 2ULL + h_b * 2ULL, cnt_h * sizeof(uint32_t)); },
                [&]() { std::memcpy(bus.c_raw.data() + off_h,   hp + td_b * 2ULL + h_b * 3ULL, cnt_h * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.s_raw.data() + off_h,   hp + td_b * 2ULL + h_b * 4ULL, cnt_h * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.c_rot.data() + off_h,   hp + td_b * 2ULL + h_b * 5ULL, cnt_h * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.s_rot.data() + off_h,   hp + td_b * 2ULL + h_b * 6ULL, cnt_h * sizeof(int32_t)); },
            };
            imp.host_pool.run_tasks(ctasks);
            prev_slot = -1;
        };

        for (uint32_t u_off = 0U; u_off < tier.B_rope; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_rope - u_off);
            if (prev_slot == cur_slot) drain_rope();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;

            kernel_dense_rope_witness<<<dim3(T, u_cnt), half, 0, imp.compute_stream>>>(
                u_off, u_cnt, tier.B_rope, T, D, imp.d_src_rope.ptr, imp.d_rope_amp.ptr, imp.d_Omega.ptr,
                imp.d_cos_lut.ptr, imp.d_sin_lut.ptr, imp.d_X.ptr,
                reinterpret_cast<int32_t*>(dp + 0ULL),
                reinterpret_cast<uint32_t*>(dp + td_b * 2ULL + h_b * 0ULL),
                reinterpret_cast<uint32_t*>(dp + td_b * 2ULL + h_b * 1ULL),
                reinterpret_cast<uint32_t*>(dp + td_b * 2ULL + h_b * 2ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 2ULL + h_b * 3ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 2ULL + h_b * 4ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 2ULL + h_b * 5ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 2ULL + h_b * 6ULL),
                reinterpret_cast<int32_t*>(dp + td_b));
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            const size_t copy_bytes = td_b * 2ULL + h_b * 6ULL + static_cast<size_t>(u_cnt) * T * half * sizeof(int32_t);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_rope();
            prev_slot = cur_slot;
            prev_off = u_off;
            prev_cnt = u_cnt;
            cur_slot ^= 1;
        }
        drain_rope();
    }

    // Pool 3C: SwiGLU (double-buffered contiguous staging, single DMA per batch)
    {
        const size_t bytes_per_swi = static_cast<size_t>(T) * D * 16ULL;
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 1024ULL) / std::max<size_t>(bytes_per_swi, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_swiglu)));
        const size_t td_b = align_up_256(static_cast<size_t>(u_batch) * T * D * sizeof(int32_t));
        imp.ensure_stage(td_b * 4ULL);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_swi = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const size_t off_td = static_cast<size_t>(prev_off) * T * D;
            const size_t cnt_td = static_cast<size_t>(prev_cnt) * T * D;
            std::vector<std::function<void()>> ctasks = {
                [&]() { std::memcpy(bus.U_gate.data() + off_td,   hp + td_b * 0ULL, cnt_td * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.V_up.data() + off_td,     hp + td_b * 1ULL, cnt_td * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.S_silu.data() + off_td,   hp + td_b * 2ULL, cnt_td * sizeof(int32_t)); },
                [&]() { std::memcpy(bus.Y_swiglu.data() + off_td, hp + td_b * 3ULL, cnt_td * sizeof(int32_t)); },
            };
            imp.host_pool.run_tasks(ctasks);
            prev_slot = -1;
        };

        for (uint32_t u_off = 0U; u_off < tier.B_swiglu; u_off += u_batch) {
            const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_swiglu - u_off);
            if (prev_slot == cur_slot) drain_swi();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;

            kernel_dense_swiglu_witness<<<dim3(T, u_cnt), D, 0, imp.compute_stream>>>(
                u_off, u_cnt, tier.B_swiglu, T, D, imp.d_src_gate.ptr, imp.d_src_up.ptr, imp.d_silu_lut.ptr,
                imp.d_X.ptr,
                reinterpret_cast<int32_t*>(dp + td_b * 0ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 1ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 2ULL),
                reinterpret_cast<int32_t*>(dp + td_b * 3ULL));
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            const size_t copy_bytes = td_b * 3ULL + static_cast<size_t>(u_cnt) * T * D * sizeof(int32_t);
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, copy_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_swi();
            prev_slot = cur_slot;
            prev_off = u_off;
            prev_cnt = u_cnt;
            cur_slot ^= 1;
        }
        drain_swi();
    }

    // Pool 4: AttentionPool (multi-warp fast kernel + single-DMA double-buffered contiguous staging!)
    {
        const size_t bytes_per_head =
            static_cast<size_t>(T) * T * 68ULL +
            static_cast<size_t>(T) * D * 36ULL +
            static_cast<size_t>(T) * 20ULL;
        // 23 arrays -> <= 23 * 256 = 5,888 bytes alignment padding
        const uint32_t h_batch = static_cast<uint32_t>(std::clamp<size_t>(
            (STAGE_SLOT_CAP_BYTES - 8192ULL) / std::max<size_t>(bytes_per_head, 1ULL),
            1ULL,
            static_cast<size_t>(tier.B_attn)));

        const size_t td4 = align_up_256(static_cast<size_t>(h_batch) * T * D * 4ULL);
        const size_t td8 = align_up_256(static_cast<size_t>(h_batch) * T * D * 8ULL);
        const size_t tt4 = align_up_256(static_cast<size_t>(h_batch) * T * T * 4ULL);
        const size_t tt8 = align_up_256(static_cast<size_t>(h_batch) * T * T * 8ULL);
        const size_t t4  = align_up_256(static_cast<size_t>(h_batch) * T * 4ULL);
        const size_t t8  = align_up_256(static_cast<size_t>(h_batch) * T * 8ULL);

        // Compute exact aligned offsets for all 23 AttentionPool arrays inside contiguous stage slot
        size_t cur = 0ULL;
        const size_t off_Qa   = cur; cur += td4;
        const size_t off_Ka   = cur; cur += td4;
        const size_t off_Va   = cur; cur += td4;
        const size_t off_Qh   = cur; cur += td4;
        const size_t off_Oa   = cur; cur += td4;
        const size_t off_Acca = cur; cur += td8;
        const size_t off_rema = cur; cur += td8;
        const size_t off_Mw   = cur; cur += tt4;
        const size_t off_bo   = cur; cur += tt4;
        const size_t off_di   = cur; cur += tt4;
        const size_t off_do   = cur; cur += tt4;
        const size_t off_bb   = cur; cur += tt4;
        const size_t off_ui   = cur; cur += tt4;
        const size_t off_re   = cur; cur += tt4;
        const size_t off_mk   = cur; cur += tt4;
        const size_t off_Ea   = cur; cur += tt4;
        const size_t off_Sqk  = cur; cur += tt8;
        const size_t off_rqk  = cur; cur += tt8;
        const size_t off_ud   = cur; cur += tt8;
        const size_t off_db   = cur; cur += tt8;
        const size_t off_jp   = cur; cur += t4;
        const size_t off_mm   = cur; cur += t8;
        const size_t off_Za   = cur; cur += t8;
        const size_t slot_total = cur;
        imp.ensure_stage(slot_total);

        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_attn = [&]() {
            if (prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const size_t o_td = static_cast<size_t>(prev_off) * T * D;
            const size_t o_tt = static_cast<size_t>(prev_off) * T * T;
            const size_t o_t  = static_cast<size_t>(prev_off) * T;
            const size_t c_td = static_cast<size_t>(prev_cnt) * T * D;
            const size_t c_tt = static_cast<size_t>(prev_cnt) * T * T;
            const size_t c_t  = static_cast<size_t>(prev_cnt) * T;

            std::vector<std::function<void()>> ctasks = {
                [&]() { std::memcpy(bus.Q_attn.data()   + o_td, hp + off_Qa,   c_td * 4ULL); },
                [&]() { std::memcpy(bus.K_attn.data()   + o_td, hp + off_Ka,   c_td * 4ULL); },
                [&]() { std::memcpy(bus.V_attn.data()   + o_td, hp + off_Va,   c_td * 4ULL); },
                [&]() { std::memcpy(bus.Q_hat.data()    + o_td, hp + off_Qh,   c_td * 4ULL); },
                [&]() { std::memcpy(bus.O_attn.data()   + o_td, hp + off_Oa,   c_td * 4ULL); },
                [&]() { std::memcpy(bus.Acc_attn.data() + o_td, hp + off_Acca, c_td * 8ULL); },
                [&]() { std::memcpy(bus.rem_attn.data() + o_td, hp + off_rema, c_td * 8ULL); },
                [&]() { std::memcpy(bus.M_win.data()    + o_tt, hp + off_Mw,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.b_out.data()    + o_tt, hp + off_bo,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.d_in.data()     + o_tt, hp + off_di,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.d_out.data()    + o_tt, hp + off_do,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.b_big.data()    + o_tt, hp + off_bb,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.u_idx.data()    + o_tt, hp + off_ui,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.raw_exp.data()  + o_tt, hp + off_re,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.m_keep.data()   + o_tt, hp + off_mk,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.E_attn.data()   + o_tt, hp + off_Ea,   c_tt * 4ULL); },
                [&]() { std::memcpy(bus.S_qk.data()     + o_tt, hp + off_Sqk,  c_tt * 8ULL); },
                [&]() { std::memcpy(bus.r_qk.data()     + o_tt, hp + off_rqk,  c_tt * 8ULL); },
                [&]() { std::memcpy(bus.u_diff.data()   + o_tt, hp + off_ud,   c_tt * 8ULL); },
                [&]() { std::memcpy(bus.d_big.data()    + o_tt, hp + off_db,   c_tt * 8ULL); },
                [&]() {
                    std::memcpy(bus.j_peak.data() + o_t, hp + off_jp, c_t * 4ULL);
                    std::memcpy(bus.m_max.data()  + o_t, hp + off_mm, c_t * 8ULL);
                    std::memcpy(bus.Z_attn.data() + o_t, hp + off_Za, c_t * 8ULL);
                },
            };
            imp.host_pool.run_tasks(ctasks);
            prev_slot = -1;
        };

        for (uint32_t h_off = 0U; h_off < tier.B_attn; h_off += h_batch) {
            const uint32_t h_cnt = std::min<uint32_t>(h_batch, tier.B_attn - h_off);
            if (prev_slot == cur_slot) drain_attn();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;

            if (D == 128U) {
                kernel_dense_attn_witness_fast<128U><<<dim3(T, h_cnt), 256, 0, imp.compute_stream>>>(
                    h_off, h_cnt, tier.B_attn, T, imp.d_src_Q.ptr, imp.d_src_K.ptr, imp.d_src_V.ptr,
                    imp.d_q_scale.ptr, imp.d_W_swa.ptr, imp.d_exp18_lut.ptr, imp.d_X.ptr,
                    reinterpret_cast<int32_t*>(dp + off_Qa),
                    reinterpret_cast<int32_t*>(dp + off_Ka),
                    reinterpret_cast<int32_t*>(dp + off_Va),
                    reinterpret_cast<int32_t*>(dp + off_Qh),
                    reinterpret_cast<uint32_t*>(dp + off_Mw),
                    reinterpret_cast<uint32_t*>(dp + off_bo),
                    reinterpret_cast<uint32_t*>(dp + off_di),
                    reinterpret_cast<uint32_t*>(dp + off_do),
                    reinterpret_cast<int64_t*>(dp + off_Sqk),
                    reinterpret_cast<int64_t*>(dp + off_rqk),
                    reinterpret_cast<int64_t*>(dp + off_mm),
                    reinterpret_cast<uint32_t*>(dp + off_jp),
                    reinterpret_cast<int64_t*>(dp + off_ud),
                    reinterpret_cast<uint32_t*>(dp + off_bb),
                    reinterpret_cast<uint32_t*>(dp + off_ui),
                    reinterpret_cast<int64_t*>(dp + off_db),
                    reinterpret_cast<uint32_t*>(dp + off_re),
                    reinterpret_cast<uint32_t*>(dp + off_mk),
                    reinterpret_cast<uint32_t*>(dp + off_Ea),
                    reinterpret_cast<int64_t*>(dp + off_Za),
                    reinterpret_cast<int64_t*>(dp + off_Acca),
                    reinterpret_cast<int32_t*>(dp + off_Oa),
                    reinterpret_cast<uint64_t*>(dp + off_rema));
            } else {
                kernel_dense_attn_witness_fast<16U><<<dim3(T, h_cnt), 128, 0, imp.compute_stream>>>(
                    h_off, h_cnt, tier.B_attn, T, imp.d_src_Q.ptr, imp.d_src_K.ptr, imp.d_src_V.ptr,
                    imp.d_q_scale.ptr, imp.d_W_swa.ptr, imp.d_exp18_lut.ptr, imp.d_X.ptr,
                    reinterpret_cast<int32_t*>(dp + off_Qa),
                    reinterpret_cast<int32_t*>(dp + off_Ka),
                    reinterpret_cast<int32_t*>(dp + off_Va),
                    reinterpret_cast<int32_t*>(dp + off_Qh),
                    reinterpret_cast<uint32_t*>(dp + off_Mw),
                    reinterpret_cast<uint32_t*>(dp + off_bo),
                    reinterpret_cast<uint32_t*>(dp + off_di),
                    reinterpret_cast<uint32_t*>(dp + off_do),
                    reinterpret_cast<int64_t*>(dp + off_Sqk),
                    reinterpret_cast<int64_t*>(dp + off_rqk),
                    reinterpret_cast<int64_t*>(dp + off_mm),
                    reinterpret_cast<uint32_t*>(dp + off_jp),
                    reinterpret_cast<int64_t*>(dp + off_ud),
                    reinterpret_cast<uint32_t*>(dp + off_bb),
                    reinterpret_cast<uint32_t*>(dp + off_ui),
                    reinterpret_cast<int64_t*>(dp + off_db),
                    reinterpret_cast<uint32_t*>(dp + off_re),
                    reinterpret_cast<uint32_t*>(dp + off_mk),
                    reinterpret_cast<uint32_t*>(dp + off_Ea),
                    reinterpret_cast<int64_t*>(dp + off_Za),
                    reinterpret_cast<int64_t*>(dp + off_Acca),
                    reinterpret_cast<int32_t*>(dp + off_Oa),
                    reinterpret_cast<uint64_t*>(dp + off_rema));
            }
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, slot_total, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_attn();
            prev_slot = cur_slot;
            prev_off = h_off;
            prev_cnt = h_cnt;
            cur_slot ^= 1;
        }
        drain_attn();
    }

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
    return bus;
}

void CudaVmEngine::test_imma_gemm_exact(
    const int32_t* A_int24_row_major,
    const uint8_t* B_int20_packed3_rm,
    int64_t* C_out_i64,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    if (M == 0U || N == 0U) {
        return;
    }
    if (K == 0U) {
        std::memset(C_out_i64, 0, static_cast<size_t>(M) * N * sizeof(int64_t));
        return;
    }
    if (!cuda_vm_available()) {
        throw std::runtime_error("No CUDA device available for test_imma_gemm_exact");
    }
    DeviceBuf<int32_t> dA;
    DeviceBuf<uint8_t> dB;
    DeviceBuf<int64_t> dC;
    dA.upload_raw(A_int24_row_major, static_cast<size_t>(M) * K);
    dB.upload_raw(B_int20_packed3_rm, static_cast<size_t>(K) * N * 3ULL);
    dC.alloc(static_cast<size_t>(M) * N);
    dC.zero();

    if ((N & 15U) == 0U) {
        const uint32_t gx = N / 16U;
        const uint32_t gy = std::min<uint32_t>((M + 63U) / 64U, 65535U);
        kernel_imma_gemm_3x3_aligned<<<dim3(gx, gy), 128>>>(dA.ptr, dB.ptr, dC.ptr, M, N, K);
    } else {
        const uint32_t gx = (N + 7U) / 8U;
        const uint32_t gy = std::min<uint32_t>((M + 15U) / 16U, 65535U);
        kernel_imma_gemm_3x3_general<<<dim3(gx, gy), 32>>>(dA.ptr, dB.ptr, dC.ptr, M, N, K);
    }
    AZKP_CUDA_CHECK(cudaGetLastError());
    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    AZKP_CUDA_CHECK(cudaMemcpy(C_out_i64, dC.ptr, static_cast<size_t>(M) * N * sizeof(int64_t), cudaMemcpyDeviceToHost));
}

}  // namespace archzkp
